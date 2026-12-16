"""CLFS V5: direct ranking loss, cone-repaired Nyström, compact spectral interpolation.
All selection uses independent sampled-pair proxies; no exact reference or target labels.
"""
import math,time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.optimize import minimize
from core_v3 import anchors,dist,distance_blocks,knn,positive_assignment,nmf_symmetric,factor,from_aff,sigma2,nbytes,sets,dense,sync
from core_v4 import run_rank as legacy,features_stats,sample_target,selected_features,score_and_gradient
EPS=1e-12

def cone_project(H):
    """Euclidean projection onto {(t,v): t>=||v||}; dot products nonnegative.
    The tiny positive floor avoids zero rows, including all-zero kernels.
    """
    H=np.array(H,dtype=float,copy=True); t=H[:,0].copy()
    if H.shape[1]==1:
        H[:,0]=np.maximum(t,1e-12);return H
    r=np.linalg.norm(H[:,1:],axis=1); good=t>=r; zero=t<=-r
    mid=~(good|zero);a=(t[mid]+r[mid])*.5
    H[mid,1:]*=(a/np.maximum(r[mid],EPS))[:,None];H[mid,0]=a
    H[zero]=0.
    H[:,0]=np.maximum(H[:,0],np.linalg.norm(H[:,1:],axis=1)*(1+1e-12)+1e-12)
    return H

def spectral(A,s2,q,device):
    B=np.exp(-dist(A,A,device)/s2);B=(B+B.T)*.5;np.fill_diagonal(B,1.)
    v,U=eigh(B);ix=np.argsort(v)[::-1][:q];v=v[ix];U=U[:,ix];keep=v>max(EPS,v[0]*1e-10)
    v=v[keep];U=U[:,keep].copy()
    if U[:,0].sum()<0:U[:,0]*=-1
    F=U*np.sqrt(v);T=U/np.sqrt(v)
    return B,F,T

def h_score(x,H,delta=None):
    """Exact scores of H H^T + diag(delta). Signed graph allowed for diagnostic baseline."""
    degree=H@H.sum(0);aff=np.empty(x.shape[1])
    if delta is not None:degree+=delta
    GX=np.asarray(x.T@H) if sp.issparse(x) else None
    d2=np.asarray(x.multiply(x).T@delta).ravel() if sp.issparse(x) and delta is not None else None
    for a in range(0,x.shape[1],128):
        b=min(x.shape[1],a+128);X=x[:,a:b] if GX is None else None;G=GX[a:b] if GX is not None else np.asarray(X.T@H);aff[a:b]=(G*G).sum(1)
        if delta is not None:
            aff[a:b]+=d2[a:b] if d2 is not None else (X*X).T@delta
    return from_aff(x,degree,aff)

def dense_nystrom(x,c,device):
    n,d=x.shape;s2=sigma2(x,c['seed'])*c.get('target_bandwidth',1.)**2;m=min(n,c['m']);A=anchors(x,m,c.get('strategy','minibatch'),c['seed']);B,F,T=spectral(A,s2,min(m,c['q']),device)
    H=np.empty((n,T.shape[1]),float)
    for i,D in distance_blocks(x,A,device):H[i:i+len(D)]=np.exp(-D/s2)@T
    original=H@H.sum(0);delta=None;out=dict(raw_nonpositive_degrees=int((original<=0).sum()),raw_min_degree=float(original.min()))
    if c['method']=='nys_diag':
        # Degree floor via added self loops, not an entrywise-nonnegative graph.
        delta=np.maximum(0.,1.-original);out.update(diag_repaired_rows=int((delta>0).sum()),diag_mass=float(delta.sum()),nonnegative_graph=False)
    elif c['method']=='nys_cone':
        changed=np.array(H[:,0]<np.linalg.norm(H[:,1:],axis=1),bool);H=cone_project(H);out.update(cone_repaired_rows=int(changed.sum()),nonnegative_graph=True)
    r=h_score(x,H,delta);b=H.nbytes+(delta.nbytes if delta is not None else 0);s=r['scores'];out.update(invalid_score_range=int(((s<-1e-8)|(s>2+1e-8)).sum()),negative_scores=int((s<-1e-8).sum()),stored_graph_bytes=b,graph_bytes=b,rank_effective=H.shape[1],effective_landmarks=m,bandwidth=s2,min_degree=float(r['degree'].min()),factor_type=c['method'])
    r.update(out);return r

def rank_pairs(target,initial=None):
    """Fixed pairwise margins from sampled target. Larger weight across top 20% boundary."""
    t=np.asarray(target);ix=np.flatnonzero(np.isfinite(t));a,b=np.triu_indices(len(ix),1);a,b=ix[a],ix[b];gap=t[b]-t[a];keep=abs(gap)>1e-4;a,b,gap=a[keep],b[keep],gap[keep]
    sign=np.sign(gap);margin=np.minimum(abs(gap),.05);top=np.zeros(len(t),bool);top[sets(t,max(1,len(ix)//5))]=True
    w=1.+3.*(top[a]!=top[b])
    if initial is not None:
        mask=np.asarray(initial,bool);w+=3.*(mask[a]!=mask[b])
    w=w/max(w.sum(),1.)
    return a,b,sign,margin,w

def rank_loss(s,pairs):
    a,b,sign,margin,w=pairs;G=np.zeros(len(s))
    if not len(a):return 0.,G
    ok=np.isfinite(s[a])&np.isfinite(s[b]);a,b,sign,margin,w=a[ok],b[ok],sign[ok],margin[ok],w[ok]
    h=np.maximum(0.,margin-sign*(s[b]-s[a]));dh=2*w*h*sign
    np.add.at(G,a,dh);np.add.at(G,b,-dh)
    return float(w@(h*h)),G

def score_vjp(P,stats,ds):
    """Vector-Jacobian product of exact represented graph feature scores."""
    u,A,B=stats;t=P.T@u;a=P.T@A;b=P.T@B;T=float(t@t);M=t@a;Q=t@b;V=Q-M*M/max(T,EPS);E=Q-(a*a).sum(0)
    good=(V>EPS)&np.isfinite(ds);s=np.full(len(V),np.nan);s[good]=E[good]/V[good];ix=np.flatnonzero(good)
    if not len(ix):return np.zeros_like(P)
    A=A[:,ix];B=B[:,ix];a=a[:,ix];b=b[:,ix];M=M[ix];sv=s[ix];g=ds[ix]/V[ix];wq=g*(1-sv);wm=2*g*sv*M/T;wt=-g*sv*(M/T)**2
    return np.outer(B@wq,t)+np.outer(u,b@wq)-2*(A*g)@a.T+np.outer(A@wm,t)+np.outer(u,a@wm)+2*wt.sum()*np.outer(u,t)

def objective(s,target,pairs,weight):
    v=np.isfinite(s)&np.isfinite(target);g=np.zeros(len(s));mse=float(np.mean((s[v]-target[v])**2)) if v.any() else 1e4
    if v.any():g[v]=2*(s[v]-target[v])/v.sum()
    h,dh=rank_loss(s,pairs);return mse+weight*h,g+weight*dh,mse,h

def optimize_rank(P0,B,stats,train,validation,audit,c,boundary=None):
    w=float(c.get('rank_weight',2.));lam=float(c.get('kernel_reg',.025));ridge=float(c.get('factor_reg',.005));scale=max(EPS,float((B*B).sum()));norm=max(EPS,float((P0*P0).sum()));shape=P0.shape
    pairs=[rank_pairs(v,boundary) for v in (train,validation,audit)]
    def val(P,t,p):
        s=score_and_gradient(P,stats);return objective(s,t,p,w)[0]
    def loss(p):
        P=p.reshape(shape);s=score_and_gradient(P,stats);obj,g,_,_=objective(s,train,pairs[0],w);R=P@P.T-B;D=P-P0
        return obj+lam*(R*R).sum()/scale+ridge*(D*D).sum()/norm,(score_vjp(P,stats,g)+4*lam*(R@P)/scale+2*ridge*D/norm).ravel()
    v0=val(P0,validation,pairs[1]);candidates=[(v0,P0.copy())];history=[]
    def cb(p):
        P=p.reshape(shape);v=val(P,validation,pairs[1]);j=len(history)+1;history.append(dict(step=j,training_objective=float(loss(p)[0]),validation_loss=v))
        if j%4==0:candidates.append((v,P.copy()))
    res=minimize(loss,P0.ravel(),method='L-BFGS-B',jac=True,bounds=[(1e-12,None)]*P0.size,callback=cb,options=dict(maxiter=int(c.get('score_steps',16)),maxls=20,maxcor=5,ftol=1e-10))
    Pf=res.x.reshape(shape);candidates.append((val(Pf,validation,pairs[1]),Pf.copy()));best,P=min(candidates,key=lambda x:x[0]);accepted=best<v0-max(1e-8,1e-4*v0)
    if not accepted:P=P0.copy()
    out=dict(score_accepted=bool(accepted),score_optimizer_iterations=int(res.nit),score_optimizer_message=str(res.message),rank_pairs_train=len(pairs[0][0]),rank_pairs_validation=len(pairs[1][0]),rank_weight=w)
    for tag,target,pp in zip(('train','validation','audit'),(train,validation,audit),pairs):
        for suffix,V in [('initial',P0),('final',P)]:
            obj,_,mse,rr=objective(score_and_gradient(V,stats),target,pp,w);out[f'score_{tag}_{suffix}']=obj;out[f'mse_{tag}_{suffix}']=mse;out[f'rank_{tag}_{suffix}']=rr
    return P,history,out

def rank_graph(x,c,device):
    n,d=x.shape;m=min(n,c['m']);q=min(m,c['q']);k=min(m,c['k0']);s2=sigma2(x,c['seed'])*c.get('target_bandwidth',1.)**2
    A=anchors(x,m,c.get('strategy','minibatch'),c['seed']);ids,ds=knn(x,A,k,device);B=np.exp(-dist(A,A,device)/s2);B=(B+B.T)*.5;np.fill_diagonal(B,1.)
    P0,_=nmf_symmetric(B,q,c['seed'],int(c.get('nmf_steps',50)));Z=positive_assignment(ids,ds,np.full(n,k),m,s2,c.get('temp',.15),B,c.get('assignment','kernel_nnls'));r=factor(x,Z,P0,device=device);initial=r['scores'].copy();F=selected_features(initial,int(c.get('score_features',48)),c['seed']);P=P0;history=[];stats={}
    if len(F)>=2:
        count=int(c.get('score_pairs',24000));train,f=sample_target(x,F,s2,count,c['seed']+319001);validation,_=sample_target(x,F,s2,count,c['seed']+319002,f);audit,_=sample_target(x,F,s2,count,c['seed']+319003,f)
        mask=np.isin(F,sets(initial,max(1,int(np.isfinite(initial).sum()*.2))));P,history,stats=optimize_rank(P0,B,features_stats(Z,f),train,validation,audit,c,mask)
        if stats['score_accepted']:r=factor(x,Z,P,device=device)
    r.update(stats,initial_scores=initial,history=history,score_probe_draws=3*int(c.get('score_pairs',24000)) if len(F)>=2 else 0,candidate_buffer_bytes=ids.nbytes+ds.nbytes,nonnegative_graph=True);return attach(r,Z,P,s2,m,c)

def attach(r,Z,P,s2,m,c):
    b=nbytes(Z)+P.nbytes;r.update(stored_graph_bytes=b,graph_bytes=b,bandwidth=s2,rank_effective=P.shape[1],effective_landmarks=m,nnz=int(Z.nnz),min_degree=float(r['degree'].min()),factor_type=c['method'],invalid_score_range=int(((r['scores']<-1e-8)|(r['scores']>2+1e-8)).sum()))
    if c.get('cert_mode')=='gap_cv':r['_cert_Z']=Z;r['_cert_P']=P
    return r

def hybrid_graph(x,c,device,A=None,spec=None):
    """Cone-project spectral landmarks; fit local nonnegative weights to cone-projected full Nyström embeddings.
    Full embeddings are streamed, never retained. P may have signed coordinates but PP^T is nonnegative.
    """
    n,d=x.shape;m=min(n,c['m']);q=min(m,c['q']);k=min(m,c['k0']);s2=sigma2(x,c['seed'])*c.get('target_bandwidth',1.)**2
    if A is None:A=anchors(x,m,c.get('strategy','minibatch'),c['seed'])
    if spec is None:spec=spectral(A,s2,q,device)
    B,F,T=spec;F=F[:,:q];P=cone_project(F);T=T[:,:q]; gram=P@P.T
    indices=np.empty((n,k),np.int32);values=np.empty((n,k),float);repaired=0;err=0.;denom=0.
    for i,D in distance_blocks(x,A,device):
        j=i+len(D);idx=np.argpartition(D,k-1,axis=1)[:,:k];distances=np.take_along_axis(D,idx,axis=1);order=np.argsort(distances,axis=1);idx=np.take_along_axis(idx,order,axis=1);distances=np.take_along_axis(distances,order,axis=1)
        H=np.exp(-D/s2)@T;repaired+=int((H[:,0]<np.linalg.norm(H[:,1:],axis=1)).sum());H=cone_project(H)
        # Convex NNLS on local spectral embeddings, projected gradient; Gram is PSD.
        K=gram[idx[:,:,None],idx[:,None,:]];target=np.einsum('bkq,bq->bk',P[idx],H);L=np.maximum(np.abs(K).sum(2).max(1),1e-12)+1e-8
        w=np.exp(np.maximum(-(distances-distances[:,0:1])/max(EPS,s2*c.get('temp',.15)),-60));w/=w.sum(1,keepdims=True)
        for _ in range(int(c.get('hybrid_steps',16))):w=np.maximum(w-(np.einsum('bij,bj->bi',K,w)-target+1e-8*w)/L[:,None],1e-12)
        pred=np.einsum('bk,bkq->bq',w,P[idx]);err+=float(((pred-H)**2).sum());denom+=float((H*H).sum());indices[i:j]=idx;values[i:j]=w
    Z=sp.csr_matrix((values.ravel(),indices.ravel(),np.arange(0,n*k+1,k,dtype=np.int32)),shape=(n,m));Z.sort_indices()
    r=factor(x,Z,P,device=device);r.update(cone_repaired_rows=repaired,cone_repaired_landmarks=int((F[:,0]<np.linalg.norm(F[:,1:],axis=1)).sum()),spectral_interpolation_relative_error=math.sqrt(err/max(EPS,denom)),nonnegative_graph=True,candidate_buffer_bytes=indices.nbytes+values.nbytes)
    return attach(r,Z,P,s2,m,c)

def adaptive_graph(x,c,device):
    """Portfolio of 3 k/q splits under a fixed storage ceiling. Validation-only selection, audit separate."""
    from plan_v5 import allocate
    n,d=x.shape;budget=int(c['budget_per_row']);m=min(n,int(c['m']));B=budget*n;shares=(.25,.5,.75);rlist=[];s2=sigma2(x,c['seed'])*c.get('target_bandwidth',1.)**2
    A=anchors(x,m,c.get('strategy','minibatch'),c['seed']);opts=[allocate(c,n,share=s) for s in shares]
    spec=spectral(A,s2,max(a['q'] for a in opts),device);seen=set();history=[]
    for a in opts:
        pair=(a['q'],a['k0'])
        if pair in seen:continue
        seen.add(pair);r=hybrid_graph(x,a,device,A,spec);rlist.append((a,r))
    # Common features chosen from the first graph, independent of validation and audit draws.
    F=selected_features(rlist[0][1]['scores'],int(c.get('score_features',48)),c['seed']);count=int(c.get('score_pairs',24000))
    if len(F)>=2:
        target,f=sample_target(x,F,s2,count,c['seed']+591101);audit,_=sample_target(x,F,s2,count,c['seed']+591102,f);initial=rlist[0][1]['scores'];mask=np.isin(F,sets(initial,max(1,int(np.isfinite(initial).sum()*.2))));vp=rank_pairs(target,mask);ap=rank_pairs(audit,mask);weight=c.get('rank_weight',2.)
        for a,r in rlist:
            v=objective(r['scores'][F],target,vp,weight)[0];au=objective(r['scores'][F],audit,ap,weight)[0];history.append(dict(q=a['q'],k=a['k0'],validation_loss=v,audit_loss=au,stored_graph_bytes=r['stored_graph_bytes']))
        best=min(range(len(history)),key=lambda i:(history[i]['validation_loss'],history[i]['stored_graph_bytes']))
    else:
        history=[dict(q=a['q'],k=a['k0'],stored_graph_bytes=r['stored_graph_bytes']) for a,r in rlist];best=0
    a,r=rlist[best];r.update(history=history,adaptive_candidates=len(history),adaptive_selected=best,adaptive_q=a['q'],adaptive_k=a['k0'],effective_q=a['q'],effective_k0=a['k0'],effective_kmax=a['k0'],score_probe_draws=2*count if len(F)>=2 else 0)
    assert r['stored_graph_bytes']<=B
    return r

def run_rank(x,c,device):
    method=c['method']
    if method in ('nys_diag','nys_cone'):return dense_nystrom(x,c,device)
    if method=='v5_rank':return rank_graph(x,c,device)
    if method=='v5_hybrid':return hybrid_graph(x,c,device)
    if method=='v5_adaptive':return adaptive_graph(x,c,device)
    return legacy(x,c,device)
