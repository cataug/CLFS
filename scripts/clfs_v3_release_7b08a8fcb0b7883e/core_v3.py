"""CLFS V3: entrywise-positive graph factors, probe-gated refinement, analytic intervals.
No external network; certificates are mathematical bounds evaluated in floating point.
"""
import time, math
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from v2_core_snapshot import anchors,distance_blocks,knn,dist,sigma2,nbytes,dense,metrics,sets,graph_rank
EPS=1e-12

def sync(device):
    if device=='cuda':
        import torch
        torch.cuda.synchronize()

def squared_rows(x):
    return np.asarray(x.multiply(x).sum(1)).ravel() if sp.issparse(x) else np.einsum('ij,ij->i',x,x)

def feature_block(n): return max(1,min(128,2_000_000//max(1,n)))

def from_aff(x,degree,aff):
    degree=np.asarray(degree,dtype=float).ravel()
    if not np.all(np.isfinite(degree)) or np.any(degree<=0): raise ValueError('Nonpositive or nonfinite graph degree')
    total=degree.sum(); mu=np.asarray(x.T@degree).ravel()/total
    second=np.empty(x.shape[1]); V=np.empty_like(second)
    if sp.issparse(x):
        second=np.asarray(x.multiply(x).T@degree).ravel(); V=np.maximum(second-total*mu**2,0.)
    else:
        for a in range(0,x.shape[1],feature_block(len(degree))):
            b=min(x.shape[1],a+feature_block(len(degree))); X=np.asarray(x[:,a:b],float)
            second[a:b]=(X*X).T@degree; Z=X-mu[a:b]; V[a:b]=(Z*Z).T@degree
    E=second-aff; good=V>np.maximum(EPS,1e-13*np.abs(second)); s=np.full(x.shape[1],np.nan); s[good]=E[good]/V[good]
    return dict(scores=s,degree=degree,energy=E,variance=V,mean=mu)

def exact(x,s2,device='cpu',materialize=False):
    """Dense and blocked paths share precision, bandwidth, self-loop convention and score formula."""
    n,d=x.shape; block=n if materialize else max(1,min(512,2_000_000//n)); deg=np.empty(n); aff=np.zeros(d)
    if device=='cuda' and not sp.issparse(x):
        import torch
        with torch.no_grad():
            T=torch.as_tensor(np.asarray(x),dtype=torch.float64,device='cuda'); norms=(T*T).sum(1)
            for i in range(0,n,block):
                j=min(n,i+block); D=(norms[i:j,None]+norms[None,:]-2*T[i:j]@T.T).clamp_min_(0); W=torch.exp(-D/s2); rows=torch.arange(j-i,device='cuda'); W[rows,rows+i]=1.
                deg[i:j]=W.sum(1).cpu().numpy()
                for a in range(0,d,128):
                    b=min(d,a+128); aff[a:b]+=(T[i:j,a:b]*(W@T[:,a:b])).sum(0).cpu().numpy()
                del W,D
    else:
        # distance_blocks always casts sparse/dense operands to float64.
        for i,D in distance_blocks(x,x,'cpu',block):
            j=i+len(D); W=np.exp(-D/s2); rr=np.arange(j-i); W[rr,rr+i]=1.; deg[i:j]=W.sum(1)
            for a in range(0,d,128):
                b=min(d,a+128); X=x[:,a:b]; Q=(X.T@W.T).T if sp.issparse(X) else W@X; aff[a:b]+=np.sum(dense(X[i:j])*Q,axis=0)
    r=from_aff(x,deg,aff);r.update(graph_bytes=int(block*n*8),stored_graph_bytes=int(n*n*8) if materialize else 0,working_graph_block_bytes=int(block*n*8),min_degree=float(deg.min()));return r

def factor(x,Z,P=None,S=None,device='cpu'):
    mass=np.asarray(Z.sum(0)).ravel(); mv=P@(P.T@mass) if P is not None else S@mass; degree=np.asarray(Z@mv).ravel(); d=x.shape[1]; aff=np.empty(d)
    # Sparse CPU reduction also supports high-dimensional RCV1 without dense n*d materialization.
    if device=='cuda' and not sp.issparse(x):
        import torch
        with torch.no_grad():
            zt=Z.T.tocsr(); T=torch.sparse_csr_tensor(torch.as_tensor(zt.indptr.astype(np.int64),device='cuda'),torch.as_tensor(zt.indices.astype(np.int64),device='cuda'),torch.as_tensor(zt.data,dtype=torch.float64,device='cuda'),size=zt.shape)
            K=torch.as_tensor(P if P is not None else S,dtype=torch.float64,device='cuda')
            for a in range(0,d,128):
                b=min(d,a+128); G=torch.sparse.mm(T,torch.as_tensor(np.ascontiguousarray(x[:,a:b]),dtype=torch.float64,device='cuda')); v=(K.T@G).square().sum(0) if P is not None else (G*(K@G)).sum(0); aff[a:b]=v.cpu().numpy()
    else:
        # Compute in column blocks: G can be sparse; never densify all n*d.
        GX=Z.T@x if sp.issparse(x) else None
        for a in range(0,d,128):
            b=min(d,a+128); G=dense(GX[:,a:b] if GX is not None else Z.T@x[:,a:b]);aff[a:b]=np.sum((P.T@G)**2,axis=0) if P is not None else np.sum(G*(S@G),axis=0)
    ans=from_aff(x,degree,aff);ans['min_degree']=float(degree.min());return ans

def nmf_symmetric(B,q,seed,steps=50):
    """Nonnegative symmetric rank-q factor: monotone safeguarded multiplicative updates."""
    m=len(B); q=min(q,m); rng=np.random.default_rng(seed+489); ix=rng.choice(m,q,replace=False)
    P=np.maximum(B[:,ix],1e-12); PP=P@P.T; P*=math.sqrt(max(EPS,float(np.sum(B*PP))/max(EPS,float(np.sum(PP*PP)))))
    scale=max(EPS,float(np.linalg.norm(B))); obj=lambda H: float(np.linalg.norm(B-H@H.T)/scale)
    history=[obj(P)]
    for _ in range(steps):
        ratio=(B@P)/np.maximum(P@(P.T@P),EPS); Q=np.maximum(P*np.sqrt(np.maximum(ratio,0)),1e-12); loss=obj(Q)
        for h in range(10):
            if loss<=history[-1]+1e-13:break
            Q=(P+Q)/2;loss=obj(Q)
        if loss>history[-1]+1e-13:break
        P=Q;history.append(loss)
        if history[-2]-loss<1e-7:break
    return P,history

def positive_assignment(ids,ds,widths,m,s2,temp,B=None,mode="softmax"):
    mask=np.arange(ids.shape[1])[None,:]<widths[:,None]
    weights=np.exp(np.maximum(-(ds-ds[:,[0]])/max(EPS,s2*temp),-60))*mask
    weights/=weights.sum(1,keepdims=True)
    if mode=='kernel_nnls':
        if B is None:raise ValueError('kernel_nnls requires representative kernel')
        # Nonnegative local kernel projection. Unlike a stochastic assignment, amplitude
        # can decrease for distant/poorly represented samples. PSD local B + ridge.
        for a in range(0,len(ids),2048):
            b=min(len(ids),a+2048);I=ids[a:b];M=mask[a:b]; target=np.exp(np.maximum(-ds[a:b]/s2,-60))*M; K=B[I[:,:,None],I[:,None,:]]; w=weights[a:b].copy();w*=np.maximum(target.max(1,keepdims=True),1e-26)
            for _ in range(20):
                den=np.einsum('bij,bj->bi',K,w)+1e-8*w;w=np.maximum(w*target/np.maximum(den,1e-30),1e-26)*M
            weights[a:b]=w
    elif mode!='softmax':raise ValueError(f'unknown assignment {mode}')
    return sp.csr_matrix((weights[mask],(np.broadcast_to(np.arange(len(ids))[:,None],ids.shape)[mask],ids[mask])),shape=(len(ids),m))

def positive_nystrom(x,A,s2,q,device,seed):
    """Conventional signed Nyström; failure is recorded, never silently clipped."""
    B=np.exp(-dist(A,A,device)/s2); v,U=eigh(B); order=np.argsort(v)[::-1][:q];v=v[order];U=U[:,order]; keep=v>max(EPS,v[0]*1e-10); F=U[:,keep]/np.sqrt(v[keep]); H=np.empty((x.shape[0],F.shape[1]),float)
    for i,D in distance_blocks(x,A,device):H[i:i+len(D)]=np.exp(-D/s2)@F
    degree=H@H.sum(0); aff=np.empty(x.shape[1]);
    GX=np.asarray(x.T@H) if sp.issparse(x) else None
    for a in range(0,x.shape[1],128):
        b=min(x.shape[1],a+128); G=GX[a:b] if GX is not None else np.asarray(x[:,a:b].T@H);aff[a:b]=(G*G).sum(1)
    r=from_aff(x,degree,aff);r.update(graph_bytes=H.nbytes+F.nbytes,stored_graph_bytes=H.nbytes,rank_effective=F.shape[1],min_degree=float(degree.min()));return r

def pair_data(x,s2,seed,count,features):
    rng=np.random.default_rng(seed);n=x.shape[0]; i=rng.integers(n,size=count);j=rng.integers(n,size=count); w=np.empty(count); block=max(1,min(1024,1_000_000//max(1,x.shape[1])))
    for a in range(0,count,block):
        b=min(count,a+block);diff=x[i[a:b]]-x[j[a:b]];w[a:b]=np.exp(-squared_rows(diff)/s2)
    # Focus on ranking boundary; labels and exact dense graph are never accessed.
    U=dense(x[i][:,features]) if sp.issparse(x) else x[np.ix_(i,features)]; V=dense(x[j][:,features]) if sp.issparse(x) else x[np.ix_(j,features)]; zz=(U-V)**2; scale=np.maximum(zz.mean(0),EPS); weight=1+(zz/scale).mean(1); weight/=weight.mean()
    return dict(i=i,j=j,w=w,U=U,V=V,weight=weight)

def pair_predict(Z,P,S,probe):
    i,j=probe['i'],probe['j'];out=np.empty(len(i))
    for a in range(0,len(i),2048):
        b=min(len(i),a+2048); L=Z[i[a:b]];R=Z[j[a:b]]
        if P is not None:out[a:b]=np.einsum('ij,ij->i',L@P,R@P)
        else:out[a:b]=np.einsum('ij,ij->i',L@S,R.toarray())
    return out

def sample_scores(pair,w):
    # Uniform ordered-pair estimate: degree-weighted central moment and graph energy.
    ww=np.maximum(w,0); U,V=pair['U'],pair['V']; t=max(EPS,2*ww.sum()); mu=(ww@(U+V))/t; den=ww@((U-mu)**2+(V-mu)**2); num=ww@((U-V)**2);return num/np.maximum(den,EPS)

def proxy(Z,P,S,probe):
    pred=pair_predict(Z,P,S,probe); err=(pred-probe['w'])**2*probe['weight']; ref=sample_scores(probe,probe['w']); est=sample_scores(probe,pred); scale=max(EPS,float(np.mean(probe['w']**2))); score=float(np.mean((ref-est)**2)); return float(err.mean()/scale+score),err/scale,score

def refined(x,ids,ds,P,S,c,s2,device,Z,r,B):
    n,m=Z.shape; widths=np.full(n,min(c['k0'],m),int); kmax=min(c['kmax'],ids.shape[1]); s=r['scores']; f=sets(s,min(48,np.isfinite(s).sum()));
    if len(f)<2:return Z,r,[],{}
    # Feature pool covers the top-20% boundary plus the low-score end.
    valid=sets(s,int(np.isfinite(s).sum())); k=max(1,len(valid)//5); f=np.unique(np.r_[valid[:min(12,len(valid))],valid[max(0,k-18):k+18]])
    count=min(int(c.get('probes',12000)),max(1024,n*4)); seed=int(c['seed']); proposal=pair_data(x,s2,seed+100031,count,f); accept=pair_data(x,s2,seed+100033,count,f); audit=pair_data(x,s2,seed+100037,count,f)
    obj,_,_=proxy(Z,P,S,accept); start=float(obj); audit0=proxy(Z,P,S,audit)[0]; hist=[]; rng=np.random.default_rng(seed+901); pol=c.get('policy','sensitivity'); accepted=0
    for step in range(int(c.get('steps',4))):
        elig=np.flatnonzero(widths<kmax)
        if not len(elig):break
        _,err,_=proxy(Z,P,S,proposal)
        degree=np.bincount(np.r_[proposal['i'],proposal['j']],minlength=n); priority=np.bincount(np.r_[proposal['i'],proposal['j']],weights=np.tile(err,2),minlength=n)/np.maximum(degree,1)
        if pol=='random':priority=rng.random(n)
        elif pol=='distance':priority=ds[:,0]
        else: priority=np.where(degree>0,priority,np.median(priority[degree>0]) if np.any(degree>0) else 0.)
        inc=min(len(elig),max(1,int(n*.20))); selected=elig[np.argsort(priority[elig],kind='stable')[-inc:]]; nw=widths.copy(); nw[selected]=np.minimum(kmax,nw[selected]+4)
        cand=positive_assignment(ids,ds,nw,m,s2,c['temp'],B,c.get('assignment','softmax')); val,new_err,new_score=proxy(cand,P,S,accept); old_val,old_err,old_score=proxy(Z,P,S,accept)
        # Conservative empirical gate, not a population-confidence certificate (acceptance pool reused).
        delta=old_err-new_err; stderr=float(delta.std(ddof=1)/math.sqrt(len(delta))) if len(delta)>1 else 0.; improvement=old_val-val
        ok=bool(improvement>max(float(c.get('gate',1e-5)),float(c.get('se_multiplier',1.0))*stderr)) if c.get('gated',True) else True
        hist.append(dict(step=step,accepted=ok,proxy_before=old_val,proxy_candidate=val,paired_se=stderr,score_proxy_before=old_score,score_proxy_candidate=new_score,nnz_before=Z.nnz,nnz_candidate=cand.nnz))
        if ok:Z=cand;widths=nw;obj=val;accepted+=1
        elif pol!='random':break
    if accepted:r=factor(x,Z,P,S,device)
    return Z,r,hist,dict(accepted_steps=accepted,accept_proxy_initial=start,accept_proxy_final=float(obj),audit_proxy_initial=float(audit0),audit_proxy_final=proxy(Z,P,S,audit)[0])

def run_rank(x,c,device):
    method=c['method'];n,d=x.shape; t=time.perf_counter();m=min(n,int(c['m'])); q=min(m,int(c['q'])); hist=[]; stats={}; timing={};
    if method in ('exact_block','exact_dense'):
        s2=sigma2(x,c['seed'])*float(c.get('target_bandwidth',1.))**2
        r=exact(x,s2,device,method=='exact_dense'); r.update(bandwidth=s2);return r
    if method in ('variance','random','all'):
        if method=='variance':
            if sp.issparse(x):s=-(np.asarray(x.multiply(x).mean(0)).ravel()-np.asarray(x.mean(0)).ravel()**2)
            else:s=-np.var(x,axis=0)
        else:s=np.random.default_rng(c['seed']).random(d) if method=='random' else np.arange(d,dtype=float)
        return dict(scores=s,graph_bytes=0,stored_graph_bytes=0)
    if method.startswith('legacy_exact'):
        r=graph_rank(x,dict(method=method.removeprefix('legacy_'),seed=c['seed'],bandwidth_multiplier=c.get('target_bandwidth',1.)),device,False);r['stored_graph_bytes']=r['graph_bytes'] if method=='legacy_exact_dense' else 0;return r
    if method.startswith('v2_'):
        name={'v2_clfs':'clfs','v2_fixed':'clfs_fixed','v2_nonnegative':'clfs_nonnegative','v2_anchor':'anchor','v2_global':'clfs_global'}[method]
        r=graph_rank(x,dict(method=name,seed=c['seed'],landmarks=m,rank=q,k0=c['k0'],kmax=c['kmax'],strategy=c.get('strategy','minibatch'),bandwidth_multiplier=c.get('target_bandwidth',1.),tolerance=.005),device,False);r['stored_graph_bytes']=r.get('factor_representation_bytes',r['graph_bytes']);return r
    s2=sigma2(x,c['seed'])*float(c.get('target_bandwidth',1.))**2
    if method=='nystrom':
        A=anchors(x,m,c.get('strategy','minibatch'),c['seed']);r=positive_nystrom(x,A,s2,q,device,c['seed']);r.update(bandwidth=s2,effective_landmarks=m);return r
    A=anchors(x,m,c.get('strategy','minibatch'),c['seed']);timing['landmarks']=time.perf_counter()-t;t=time.perf_counter();km=min(m,c['kmax'] if method=='v3_adaptive' else c['k0']);ids,ds=knn(x,A,km,device);timing['neighbors']=time.perf_counter()-t;t=time.perf_counter();B=np.exp(-dist(A,A,device)/s2);B=(B+B.T)/2;np.fill_diagonal(B,1.); P=S=None
    if method=='v3_full':S=np.maximum(B,1e-15)
    elif method=='v3_clipped':
        v,U=eigh(B);order=np.argsort(v)[::-1][:q];F=U[:,order]*np.sqrt(np.maximum(v[order],0));S=np.maximum(F@F.T,0);np.fill_diagonal(S,np.maximum(S.diagonal(),EPS))
    elif method=='v3_rbf_factor':
        ix=np.random.default_rng(c['seed']+489).choice(m,q,replace=False);P=np.maximum(B[:,ix],1e-12); PP=P@P.T;P*=math.sqrt(max(EPS,float(np.sum(B*PP))/max(EPS,float(np.sum(PP*PP)))))
    else:P,h=nmf_symmetric(B,q,c['seed'],int(c.get('nmf_steps',50)));stats['nmf_objective_initial']=h[0];stats['nmf_objective_final']=h[-1];stats['nmf_iterations']=len(h)-1
    timing['correction']=time.perf_counter()-t;t=time.perf_counter();widths=np.full(n,min(km,c['k0']),int);Z=positive_assignment(ids,ds,widths,m,s2,c['temp'],B,c.get('assignment','softmax'));r=factor(x,Z,P,S,device);initial=r['scores'].copy();timing['initial_scoring']=time.perf_counter()-t;t=time.perf_counter()
    if method=='v3_adaptive': Z,r,hist,refstats=refined(x,ids,ds,P,S,c,s2,device,Z,r,B);stats.update(refstats)
    timing['refinement']=time.perf_counter()-t;corebytes=(P.nbytes if P is not None else S.nbytes);r.update(stats,history=hist,initial_scores=initial,graph_bytes=nbytes(Z)+corebytes,stored_graph_bytes=nbytes(Z)+corebytes,candidate_buffer_bytes=ids.nbytes+ds.nbytes,nnz=int(Z.nnz),bandwidth=s2,timing=timing,effective_landmarks=m,rank_effective=P.shape[1] if P is not None else None,min_factor=float((P if P is not None else S).min()),factor_type='nonnegative_low_rank' if P is not None else 'nonnegative_dense_core');return r

def group_partition(x,m,bins,seed,device):
    A=anchors(x,min(m,x.shape[0]),'minibatch',seed); ix,ds=knn(x,A,1,device); ix=ix.ravel(); rr=np.sqrt(np.maximum(ds.ravel(),0)); groups=[]; centers=[]; radii=[]; gid=np.empty(x.shape[0],np.int32)
    for a in range(len(A)):
        rows=np.flatnonzero(ix==a)
        if not len(rows):continue
        rows=rows[np.argsort(rr[rows],kind='stable')]
        for chunk in np.array_split(rows,min(bins,len(rows))):
            gid[chunk]=len(groups);groups.append(chunk);centers.append(A[a]);radii.append(float(rr[chunk].max()))
    return groups,np.asarray(centers),np.asarray(radii),gid

def weighted_moments(x,w):
    """Variance of each feature for positive weight vector, with bounded dense buffers."""
    out=np.empty(x.shape[1]); total=w.sum()
    if total<=0:return np.zeros_like(out)
    for a in range(0,x.shape[1],feature_block(x.shape[0])):
        b=min(x.shape[1],a+feature_block(x.shape[0])); V=dense(x[:,a:b]).astype(float);mu=w@V/total; Z=V-mu;out[a:b]=w@(Z*Z)
    return out

def interval_certificate(x,scores,s2,c,device,reference=None):
    """Triangle inequality yields rigorous real-arithmetic affinity bounds. Exact block
    replacements tighten intervals with explicitly counted pair work. No directed rounding.
    L and U bound reference W, NOT W approximation; certificate independent of rank method.
    """
    n,d=x.shape;start=time.perf_counter();groups,A,radii,gid=group_partition(x,int(c.get('cert_m',128)),int(c.get('bins',2)),c['seed']+700,device);g=len(groups);counts=np.bincount(gid,minlength=g).astype(float)
    R=np.sqrt(np.maximum(dist(A,A,device),0)); pad=radii[:,None]+radii[None,:]+1e-8*(1+R+radii[:,None]+radii[None,:]); lo=np.exp(-(R+pad)**2/s2);hi=np.exp(-np.maximum(R-pad,0)**2/s2);lo=np.maximum(0,(lo+lo.T)/2-1e-13);hi=np.minimum(1,(hi+hi.T)/2+1e-13)
    # group statistics, with a common shift to avoid subtractive cancellation.
    G=sp.csr_matrix((np.ones(n),(gid,np.arange(n))),shape=(g,n));dl=(lo@counts)[gid];du=(hi@counts)[gid];elo=np.zeros(d);ehi=np.zeros(d)
    for a in range(0,d,feature_block(n)):
        b=min(d,a+feature_block(n));V=dense(x[:,a:b]).astype(float);V-=V.mean(0); ss=G@V;tt=G@(V*V)
        elo[a:b]=(lo@counts)@tt-np.sum(ss*(lo@ss),axis=0);ehi[a:b]=(hi@counts)@tt-np.sum(ss*(hi@ss),axis=0)
    # Exact corrections for a chosen budget of unordered group-pair blocks.
    # Using n^2 ordered pair accounting; no hidden O(n^2) allocation.
    fraction=float(c.get('cert_fraction',0.)); cap=min(int(fraction*n*n),int(c.get('cert_pair_cap',2_000_000)),max(1,150_000_000//max(1,d)))
    if c.get('cert_exact_all',False) and n<=1000 and n*n*d<=150_000_000:cap=n*n
    ai,bi=np.triu_indices(g); mult=np.where(ai==bi,1,2); cost=mult*counts[ai]*counts[bi]; priority=(hi[ai,bi]-lo[ai,bi])*cost; order=np.argsort(-priority,kind='stable'); used=blocks=0
    if cap>0:
        for ix in order:
            a=int(ai[ix]);b=int(bi[ix]);nc=int(cost[ix]);mu=int(mult[ix]);ia=groups[a];ib=groups[b]
            if used+nc>cap or len(ia)*len(ib)>2_000_000:continue
            W=np.exp(-dist(x[ia],x[ib],device)/s2)
            if a==b:W=(W+W.T)/2;np.fill_diagonal(W,1.)
            for bound,D,E in ((lo,dl,elo),(hi,du,ehi)):
                C=W-bound[a,b]; rs=C.sum(1);cs=C.sum(0)
                D[ia]+=rs
                if a!=b:D[ib]+=cs
                for j in range(0,d,128):
                    k=min(d,j+128); X=dense(x[ia,j:k]).astype(float);Y=dense(x[ib,j:k]).astype(float);center=(X.mean(0)+Y.mean(0))/2;X-=center;Y-=center
                    E[j:k]+=mu*.5*(rs@(X*X)+cs@(Y*Y)-2*np.sum(X*(C@Y),axis=0))
            used+=nc;blocks+=1
            if used==cap:break
    dl=np.maximum(0,dl-1e-9*np.maximum(1,abs(dl)));du+=1e-9*np.maximum(1,abs(du)); vl=weighted_moments(x,dl);vu=weighted_moments(x,du);slack=1e-8*np.maximum.reduce([np.ones(d),np.abs(elo),np.abs(ehi),np.abs(vu)])
    lower=np.maximum(0,elo-slack)/np.maximum(vu+slack,EPS);upper=np.full(d,np.inf); ok=vl>slack;upper[ok]=(np.maximum(0,ehi[ok])+slack[ok])/(vl[ok]-slack[ok]);
    # Exact ranking domain = nonconstant features (for RBF positive degree). Match with numerical score domain.
    nonconst=weighted_moments(x,np.ones(n))>EPS; finite=np.isfinite(scores); domains=bool(np.array_equal(nonconst,finite)); valid=np.flatnonzero(nonconst); common=valid[np.isfinite(upper[valid])];out=dict(cert_groups=g,cert_pair_budget=cap,cert_pairs_evaluated=used,cert_exact_fraction=used/(n*n),cert_exact_blocks=blocks,cert_applicable=domains,cert_finite_fraction=len(common)/max(1,len(valid)),cert_mean_width=float(np.mean(upper[common]-lower[common])) if common.size else None,cert_min_degree_lower=float(dl.min()),cert_min_degree_upper=float(du.min()),cert_numeric_only=True)
    for f in (.1,.2,.5):
        k=max(1,int(len(valid)*f));key=str(f); chosen=sets(scores,k);other=np.setdiff1d(valid,chosen); gap=float(lower[other].min()-upper[chosen].max()) if domains and len(chosen)==k and len(other) else -np.inf; certified=bool(gap>0);out['cert_gap_'+key]=gap;out['cert_top_'+key]=certified
        if reference is not None:out['cert_violation_'+key]=bool(certified and set(chosen)!=set(sets(reference,k)))
    if reference is not None:
        r=np.asarray(reference); sel=np.isfinite(r)&nonconst;out['cert_coverage']=float(np.mean((r[sel]>=lower[sel]-1e-8)&(r[sel]<=upper[sel]+1e-8))) if sel.any() else None;out['cert_reference_domain_match']=bool(np.array_equal(np.isfinite(r),nonconst))
    out['cert_runtime']=time.perf_counter()-start;out['interval_lower']=lower;out['interval_upper']=upper; return out
