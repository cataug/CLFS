#!/usr/bin/env bash
set -euo pipefail
ROOT=${CLFS_ROOT:-/home/tahiti/CLFS_Revision}
PY=${CLFS_PYTHON:-/home/tahiti/Malashin_Projects/.venv_a100/bin/python}
MODE=${1:-all}; WORKERS=${2:-4}; DEVICE=${3:-auto}
SRC="$ROOT/scripts/clfs_v3_release_7b08a8fcb0b7883e"
mkdir -p "$SRC"
# Embedded source: no wget, pip, new venv, or edits to V2.
TMP="$SRC/.core_v3.py.install.$$"
cat > "$TMP" <<'CLFS_V3_EMBED_0_END'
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
CLFS_V3_EMBED_0_END
if [[ -f "$SRC/core_v3.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/core_v3.py"; then echo "[ERROR] Existing V3 release source differs: $SRC/core_v3.py" >&2; rm -f "$TMP"; exit 3; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/core_v3.py"; fi
TMP="$SRC/.data_v3.py.install.$$"
cat > "$TMP" <<'CLFS_V3_EMBED_1_END'
"""V2-compatible local readers, copied from the original V2 source; V2 cache is read-only."""
import os,re,json,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import scipy.sparse as sp
from scipy.io import arff
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.datasets import make_classification,make_blobs,make_moons
ROOT=Path(os.environ.get('CLFS_ROOT','/home/tahiti/CLFS_Revision'))
DATA=ROOT/'datasets'; RAW=ROOT/'V3/raw_cache'; LEGACY_RAW=ROOT/'V2/raw_cache'
RAW.mkdir(parents=True,exist_ok=True)
def log(s): print(time.strftime('[%H:%M:%S]'),s,flush=True)
def decode(z): return z.decode('utf-8',errors='replace') if isinstance(z,bytes) else z

def fields(line):
    out=[]; buf=[]; quote=None; esc=False
    for c in line:
        if esc: buf.append(c); esc=False; continue
        if c=='\\' and quote: esc=True; continue
        if quote:
            if c==quote: quote=None
            else: buf.append(c)
        elif c in ('\"',"'"): quote=c
        elif c==',': out.append(''.join(buf).strip()); buf=[]
        else: buf.append(c)
    out.append(''.join(buf).strip()); return out

def manual_arff(path,target,ignored):
    names=[]; types=[]; defaults=[]; indata=False; rows=[]; ri=[]; ci=[]; vv=[]; yy=[]; sparse_mode=None
    with path.open(encoding='utf-8',errors='replace') as f:
        for ln in f:
            l=ln.strip()
            if not l or l.startswith('%'): continue
            if not indata:
                if l.lower().startswith('@attribute'):
                    m=re.match(r"(?i)^@attribute\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))\s+(.+)$",l)
                    if not m: raise ValueError(f'Cannot parse attribute: {l[:200]}')
                    nm=next(x for x in m.groups()[:3] if x is not None); typ=m.group(4); names.append(nm); numeric=typ.lower() in ('numeric','real','integer'); types.append(numeric); defaults.append('0' if numeric else (fields(typ[1:-1])[0] if typ.startswith('{') else '?'))
                elif l.lower().startswith('@data'):
                    indata=True; ti=names.index(target); keep=[i for i,nm in enumerate(names) if i!=ti and nm not in ignored]; mapping={j:i for i,j in enumerate(keep)}; numeric_only=all(types[j] for j in keep)
                continue
            if sparse_mode is None: sparse_mode=l.startswith('{') and numeric_only
            if l.startswith('{'):
                entries={}
                for part in fields(l[1:-1]):
                    if not part: continue
                    k,v=part.split(None,1); entries[int(k)]=v
                if sparse_mode:
                    y=entries.get(ti,defaults[ti]);
                    if y=='?': continue
                    row=len(yy); yy.append(y)
                    for j,v in entries.items():
                        if j in mapping:
                            z=np.nan if v=='?' else float(v)
                            if z!=0: ri.append(row); ci.append(mapping[j]); vv.append(z)
                    continue
                vals=[entries.get(j,defaults[j]) for j in range(len(names))]
            else: vals=fields(l)
            if len(vals)!=len(names): raise ValueError(f'ARFF row width mismatch {len(vals)}/{len(names)}')
            if sparse_mode: raise ValueError('Mixed dense/sparse ARFF unsupported by sparse path')
            rows.append(vals)
    if sparse_mode:
        X=sp.csr_matrix((np.array(vv,np.float32),(ri,ci)),shape=(len(yy),len(keep))); return X,np.asarray(yy)
    frame=pd.DataFrame(rows,columns=names)
    for j,nm in enumerate(names):
        if types[j]: frame[nm]=pd.to_numeric(frame[nm].replace('?',np.nan),errors='raise')
        else: frame[nm]=frame[nm].replace('?',np.nan)
    y=frame.pop(target); v=y.notna(); return frame.loc[v].drop(columns=list(ignored),errors='ignore').reset_index(drop=True),y[v].to_numpy()

def build_raw(ds):
    path=RAW/f'{ds}.joblib'
    if path.exists() or (LEGACY_RAW/f'{ds}.joblib').exists(): return
    folder=DATA/'openml'/ds; meta=json.loads((folder/'metadata.json').read_text()); target=meta.get('target'); targets=set(meta.get('task_targets',{}).values())-{''};
    if len(targets)==1: target=next(iter(targets))
    if not target: raise ValueError(f'Missing target {ds}')
    import xml.etree.ElementTree as ET
    ignored=set()
    for el in ET.parse(folder/'dataset.xml').getroot().iter():
        if el.tag.split('}')[-1] in ('ignore_attribute','row_id_attribute') and el.text: ignored.update(s.strip() for s in el.text.split(','))
    try:
        rec,_=arff.loadarff(folder/'data.arff'); frame=pd.DataFrame(rec); del rec
        y=frame.pop(target).map(decode); valid=y.notna()&(y.astype(str)!='?'); frame=frame.loc[valid].drop(columns=list(ignored),errors='ignore').reset_index(drop=True); y=y[valid].to_numpy()
        for col in frame.select_dtypes(include=['object']).columns: frame[col]=frame[col].map(decode).replace('?',np.nan)
        X=frame
    except (NotImplementedError,ValueError,TypeError) as exc:
        log(f'ARFF fallback {ds}: {exc}'); X,y=manual_arff(folder/'data.arff',target,ignored)
    if isinstance(X,pd.DataFrame) and all(pd.api.types.is_numeric_dtype(z) for z in X.dtypes): X=X.to_numpy(dtype=np.float32)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp'); joblib.dump((X,y),tmp,compress=0); os.replace(tmp,path); log(f'RAW {ds} {X.shape}')

@lru_cache(maxsize=1)
def real(ds):
    if ds=='covertype':
        with np.load(DATA/'large/covertype/data.npz',allow_pickle=False) as f: return f['X'],f['y']
    if ds=='rcv1': return sp.load_npz(DATA/'large/rcv1/X.npz').tocsr(),sp.load_npz(DATA/'large/rcv1/y.npz').tocsr()
    build_raw(ds)
    p=LEGACY_RAW/f'{ds}.joblib'
    return joblib.load(p if p.exists() else RAW/f'{ds}.joblib',mmap_mode='r')

def synthetic(c):
    n=c['n'] or 100000; d=c.get('d',64); rng=np.random.default_rng(c['seed']); g=c.get('geometry','classification'); l=c.get('severity',0.); r=c.get('imbalance',1)
    if g=='classification': X,y=make_classification(n_samples=n,n_features=d,n_informative=max(2,d//4),n_redundant=d//8,weights=[r/(r+1),1/(r+1)],flip_y=0,random_state=c['seed'])
    elif g=='moons':
        Z,y=make_moons(n_samples=n,noise=.025+.3*l,random_state=c['seed']); X=Z@rng.normal(size=(2,d))+rng.normal(scale=.04,size=(n,d))
    else:
        X,y=make_blobs(n_samples=n,n_features=d,centers=4,random_state=c['seed'])
        if g=='density': X[y==0]*=1+4*l
        if g=='anisotropic':
            # Rotated anisotropy survives independent feature standardization.
            q,_=np.linalg.qr(rng.normal(size=(d,d))); X=(X@q)*np.geomspace(1,1+30*l,d); X=X@q.T
        if g=='outliers':
            ids=rng.choice(n,int(n*l*.1),replace=False); X[ids]+=rng.normal(scale=20,size=(len(ids),d))
    return X.astype(np.float32),y

def take(x,ids): return x.iloc[ids].reset_index(drop=True) if isinstance(x,pd.DataFrame) else x[ids]

def sample(c):
    x,y=synthetic(c) if c['dataset']=='synthetic' else real(c['dataset']); rng=np.random.default_rng(c['seed']); n=c['n']; total=x.shape[0]
    if c['stage']=='E06' and n>total: return None,None,'size exceeds dataset'
    if c['stage']=='E09' and c['dataset'] not in ('synthetic','covertype'):
        y=np.asarray(y); labs,cnts=np.unique(y,return_counts=True); order=np.argsort(cnts)[::-1]
        if len(order)<2: return None,None,'less than two classes'
        major,minor=labs[order[:2]]; r=c['imbalance']; ids0=np.flatnonzero(y==major); ids1=np.flatnonzero(y==minor); a=min(len(ids0),max(2,n*r//(r+1)),len(ids1)*r); b=min(len(ids1),a//r)
        if b<4: return None,None,'minority too small for held-out protocol'
        ids=np.concatenate([rng.choice(ids0,b*r,False),rng.choice(ids1,b,False)]); rng.shuffle(ids)
    else: ids=np.arange(total) if n==0 or n>=total else rng.permutation(total)[:n]
    return take(x,ids),y[ids],None

def preprocess(A,B=None,scale=True):
    if sp.issparse(A):
        def fix(z):
            z=z.astype(np.float64).tocsr(copy=True); z.data[~np.isfinite(z.data)]=0; z.eliminate_zeros(); return z
        return fix(A),fix(B) if B is not None else None
    if isinstance(A,pd.DataFrame):
        num=A.select_dtypes(include='number').columns.tolist(); cat=[c for c in A if c not in num]; ts=[]
        if num: ts.append(('num',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler() if scale else 'passthrough')]),num))
        if cat: ts.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=True,dtype=np.float64))]),cat))
        tr=ColumnTransformer(ts,sparse_threshold=.3)
    else: tr=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler() if scale else 'passthrough')])
    return tr.fit_transform(A).astype(np.float64),tr.transform(B).astype(np.float64) if B is not None else None
CLFS_V3_EMBED_1_END
if [[ -f "$SRC/data_v3.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/data_v3.py"; then echo "[ERROR] Existing V3 release source differs: $SRC/data_v3.py" >&2; rm -f "$TMP"; exit 3; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/data_v3.py"; fi
TMP="$SRC/.v2_core_snapshot.py.install.$$"
cat > "$TMP" <<'CLFS_V3_EMBED_2_END'
"""Independent CLFS V2 numerical engine. No network or dependency installation."""
import time,os,fcntl,hashlib
from pathlib import Path
import joblib
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr, kendalltau
from sklearn.cluster import MiniBatchKMeans, KMeans, kmeans_plusplus
from sklearn.metrics.pairwise import euclidean_distances

DELTA=1e-12

def dense(x): return x.toarray() if sp.issparse(x) else np.asarray(x)
def nbytes(x): return x.data.nbytes+x.indices.nbytes+x.indptr.nbytes if sp.issparse(x) else x.nbytes

def dist(x,y,device='cpu'):
    if device=='cuda' and not sp.issparse(x) and not sp.issparse(y):
        import torch
        with torch.no_grad():
            a=torch.as_tensor(np.asarray(x),dtype=torch.float64,device='cuda'); b=torch.as_tensor(np.asarray(y),dtype=torch.float64,device='cuda')
            return ((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T).clamp_min_(0).cpu().numpy()
    return euclidean_distances(x,y,squared=True).astype(np.float64,copy=False).clip(0)

def sigma2(x,seed):
    rng=np.random.default_rng(seed); n,d=x.shape; values=[]
    for _ in range(20):
        b=min(1000,max(1,2000000//d)); i=rng.integers(n,size=b); j=rng.integers(n,size=b); diff=x[i]-x[j]
        v=np.asarray(diff.multiply(diff).sum(1)).ravel() if sp.issparse(diff) else np.einsum('ij,ij->i',diff,diff,dtype=np.float64)
        values.extend(v[v>0].tolist())
    return max(1e-12,float(np.median(values)) if values else 1.)

def distance_blocks(x,a,device='cpu',block=None):
    n,m=x.shape[0],a.shape[0]; d=x.shape[1]
    block=block or max(1,min(2048,2000000//max(m,1),2048 if sp.issparse(x) else 8000000//max(d,1)))
    if device=='cuda' and not sp.issparse(x) and not sp.issparse(a):
        import torch
        with torch.no_grad():
            A=torch.as_tensor(np.asarray(a),dtype=torch.float64,device='cuda'); an=(A*A).sum(1)
            for i in range(0,n,block):
                X=torch.as_tensor(np.asarray(x[i:i+block]),dtype=torch.float64,device='cuda'); D=((X*X).sum(1)[:,None]+an[None,:]-2*X@A.T).clamp_min_(0); yield i,D.cpu().numpy()
        return
    A=a.astype(np.float64,copy=False) if sp.issparse(a) else np.asarray(a,dtype=np.float64)
    an=np.asarray(A.multiply(A).sum(1)).ravel() if sp.issparse(A) else np.einsum('ij,ij->i',A,A)
    for i in range(0,n,block):
        X=x[i:i+block].astype(np.float64,copy=False); xn=np.asarray(X.multiply(X).sum(1)).ravel() if sp.issparse(X) else np.einsum('ij,ij->i',X,X)
        cross=X@A.T if not sp.issparse(A) or sp.issparse(X) else (A@X.T).T
        yield i,np.maximum(xn[:,None]+an[None,:]-2*dense(cross),0)

def knn(x,a,k,device='cpu'):
    n,m=x.shape[0],a.shape[0]; k=min(k,m); ids=np.empty((n,k),np.int32); ds=np.empty((n,k),np.float64)
    for i,z in distance_blocks(x,a,device):
        ix=np.argpartition(z,k-1,axis=1)[:,:k]; v=np.take_along_axis(z,ix,1); order=np.argsort(v,axis=1); ids[i:i+len(z)]=np.take_along_axis(ix,order,1); ds[i:i+len(z)]=np.take_along_axis(v,order,1)
    return ids,ds

def cover_landmarks(x,m,seed,fermat=False):
    # Label-free adaptation: fixed quantile radius, not author's active-learning pipeline.
    rng=np.random.default_rng(seed); ids=rng.choice(x.shape[0],min(4000,x.shape[0]),replace=False); p=x[ids]; D=dist(p,p); n=len(ids)
    if fermat:
        k=min(16,n-1)
        if k<1: return dense(p)
        np.fill_diagonal(D,np.inf); ix=np.argpartition(D,k-1,axis=1)[:,:k]; w=np.maximum(np.take_along_axis(D,ix,1),1e-15) # Euclidean length^2
        G=sp.csr_matrix((w.ravel(),(np.repeat(np.arange(n),k),ix.ravel())),shape=(n,n)); G=G.maximum(G.T); D=dijkstra(G,directed=False); np.fill_diagonal(D,0)
    positive=D[np.isfinite(D)&(D>0)]; r=float(np.quantile(positive,.10)) if positive.size else 1.; C=D<=r
    covered=np.zeros(n,bool); used=np.zeros(n,bool); selected=[]
    for _ in range(min(m,n)):
        gains=C[:,~covered].sum(1).astype(np.int64); gains[used]=-1; j=int(np.argmax(gains)); selected.append(j); used[j]=True; covered|=C[j]
    return dense(p[selected])

def anchors(x,m,strategy,seed):
    n=x.shape[0]; m=min(n,m); rng=np.random.default_rng(seed)
    if strategy=='random': return dense(x[rng.choice(n,m,replace=False)])
    if strategy=='kmeans++': return dense(kmeans_plusplus(x,m,random_state=seed)[0])
    if strategy in ('probcover_adapt','fermat_cover_adapt','probcover'): return cover_landmarks(x,m,seed,strategy=='fermat_cover_adapt')
    if strategy=='farthest':
        ids=[int(rng.integers(n))]; u=dist(x,x[ids]).ravel()
        for _ in range(1,m):
            u[ids]=-1; j=int(u.argmax()); ids.append(j); u=np.minimum(u,dist(x,x[[j]]).ravel())
        return dense(x[ids])
    if strategy in ('lloyd_random','lloyd_plus'):
        return KMeans(n_clusters=m,init='random' if strategy=='lloyd_random' else 'k-means++',n_init=3,max_iter=100,random_state=seed).fit(x).cluster_centers_
    fit=x if n<=50000 else x[rng.choice(n,50000,replace=False)]
    return MiniBatchKMeans(n_clusters=m,init='random' if strategy=='minibatch_random' else 'k-means++',n_init=3,max_iter=100,batch_size=min(n,4096),random_state=seed).fit(fit).cluster_centers_

def moments(x,degree):
    if not np.all(np.isfinite(degree)) or np.min(degree)<=0: raise ValueError('Nonpositive or nonfinite graph degree')
    total=degree.sum(); mu=np.asarray(x.T@degree).ravel()/total
    if sp.issparse(x): sec=np.asarray(x.multiply(x).T@degree).ravel().astype(float)
    else:
        sec=np.empty(x.shape[1]); b=max(1,min(128,2000000//x.shape[0]))
        for j in range(0,x.shape[1],b):
            z=np.asarray(x[:,j:j+b],dtype=float); sec[j:j+z.shape[1]]=(z*z).T@degree
    return mu,np.maximum(sec-total*mu*mu,0)

def score(x,degree,aff):
    mu,V=moments(x,degree); E=V-(aff-degree.sum()*mu*mu); s=E/(V+DELTA); s[V<=DELTA]=np.nan
    return dict(scores=s,energy=E,variance=V,degree=degree,mean=mu)

def factor_score(x,z,S=None,F=None,device='cpu'):
    mass=np.asarray(z.sum(0)).ravel(); lowrank=F is not None; K=S
    degree=np.asarray(z@(F@(F.T@mass) if lowrank else K@mass)).ravel(); d=x.shape[1]
    if device=='cuda' and not sp.issparse(x):
        import torch
        # All feature quadratic forms accumulated in float64 on CUDA; CSR assignments remain sparse.
        zt=z.T.tocsr(); T=torch.sparse_csr_tensor(torch.as_tensor(zt.indptr.astype(np.int64),device='cuda'),torch.as_tensor(zt.indices.astype(np.int64),device='cuda'),torch.as_tensor(zt.data,dtype=torch.float64,device='cuda'),size=zt.shape)
        D=torch.as_tensor(degree,dtype=torch.float64,device='cuda'); Kt=torch.as_tensor(F if lowrank else K,dtype=torch.float64,device='cuda'); mass_t=torch.as_tensor(mass,dtype=torch.float64,device='cuda'); total=D.sum(); E=np.empty(d); V=np.empty(d); mu=np.empty(d)
        if bool((D<=0).any().item()): raise ValueError('Nonpositive graph degree')
        for j in range(0,d,128):
            X=torch.as_tensor(np.asarray(x[:,j:j+128]),dtype=torch.float64,device='cuda'); mean=(X.T@D)/total; var=((X*X).T@D-total*mean**2).clamp_min_(0); G=torch.sparse.mm(T,X)-mass_t[:,None]*mean[None,:]; en=var-((Kt.T@G).square().sum(0) if lowrank else (G*(Kt@G)).sum(0)); b=j+X.shape[1]; E[j:b]=en.cpu().numpy(); V[j:b]=var.cpu().numpy(); mu[j:b]=mean.cpu().numpy()
        scores=E/(V+DELTA); scores[V<=DELTA]=np.nan; return dict(scores=scores,energy=E,variance=V,degree=degree,mean=mu)
    G=z.T@x
    # Sparse product G remains sparse until reduced feature blocks.
    aff=np.empty(d)
    for j in range(0,d,128):
        V=np.asarray(dense(G[:,j:j+128]),dtype=float); aff[j:j+V.shape[1]]=np.sum((F.T@V)**2,axis=0) if lowrank else np.sum(V*(K@V),axis=0)
    return score(x,degree,aff)

def factor_h_score(x,H):
    degree=H@H.sum(0); G=np.asarray(x.T@H).T; return score(x,degree,np.sum(G*G,axis=0))

def matrix_score(x,W):
    d=x.shape[1]; degree=np.asarray(W.sum(1)).ravel(); aff=np.zeros(d)
    for a in range(0,d,max(1,min(128,2000000//x.shape[0]))):
        b=min(d,a+max(1,min(128,2000000//x.shape[0]))); V=dense(x[:,a:b]).astype(float); aff[a:b]=np.sum(V*(W@V),axis=0)
    return score(x,degree,aff)

def exact(x,s2,device,materialize=False,need_graph=False):
    n,d=x.shape; start=time.perf_counter(); peak_graph=0
    if materialize or need_graph:
        W=np.exp(-dist(x,x,device)/s2); ans=matrix_score(x,W); peak_graph=W.nbytes
        if need_graph: ans['W']=W
    else:
        degree=np.empty(n); aff=np.zeros(d); block=max(1,min(512,2000000//n)); peak_graph=block*n*8
        # Dense GPU: entire data matrix retained when within budget; block W never leaves GPU.
        if device=='cuda' and not sp.issparse(x):
            import torch
            T=torch.as_tensor(np.asarray(x),dtype=torch.float64,device='cuda'); norms=(T*T).sum(1)
            with torch.no_grad():
                for i in range(0,n,block):
                    j=min(i+block,n); W=torch.exp(-(norms[i:j,None]+norms[None,:]-2*T[i:j]@T.T).clamp_min_(0)/s2); degree[i:j]=W.sum(1).cpu().numpy()
                    for a in range(0,d,128):
                        b=min(a+128,d); aff[a:b]+=(T[i:j,a:b]*(W@T[:,a:b])).sum(0).cpu().numpy()
                    del W
            del T
        else:
            for i in range(0,n,block):
                j=min(i+block,n); W=np.exp(-dist(x[i:j],x,device)/s2); degree[i:j]=W.sum(1)
                for a in range(0,d,128):
                    b=min(a+128,d); V=x[:,a:b]; Q=(V.T@W.T).T if sp.issparse(V) else W@V; aff[a:b]+=np.sum(dense(V[i:j])*Q,axis=0)
        ans=score(x,degree,aff)
    ans.update(runtime=time.perf_counter()-start,graph_bytes=peak_graph,bandwidth=s2,history=[]); return ans

def sets(s,k):
    ids=np.flatnonzero(np.isfinite(s)); return ids[np.argsort(s[ids],kind='stable')[:k]]

def metrics(a,b):
    a=np.asarray(a); b=np.asarray(b); ok=np.isfinite(a)&np.isfinite(b); out={'valid_reference':int(np.isfinite(a).sum()),'valid_candidate':int(np.isfinite(b).sum()),'common_features':int(ok.sum())}
    if ok.sum()>=2:
        A=a[ok]; B=b[ok]; out.update(spearman=float(spearmanr(A,B).statistic),kendall=float(kendalltau(A,B).statistic),score_mae=float(np.mean(abs(A-B))),score_rmse=float(np.sqrt(np.mean((A-B)**2))),relative_l2=float(np.linalg.norm(A-B)/max(np.linalg.norm(A),DELTA)))
    for k in sorted(set([20,50,100,200]+[max(1,int(np.isfinite(a).sum()*f)) for f in (.05,.1,.2,.5)])):
        if k>=np.isfinite(a).sum(): continue
        A=set(sets(a,k)); B=set(sets(b,k)); out[f'jaccard_{k}']=len(A&B)/max(1,len(A|B)); out[f'precision_{k}']=len(A&B)/k
    for f in (.05,.1,.2,.5):
        k=max(1,int(np.isfinite(a).sum()*f)); A=set(sets(a,k)); B=set(sets(b,k)); out[f'jaccard_frac_{f}']=len(A&B)/max(1,len(A|B))
    return out

def assign(ids,ds,widths,m,s2,local):
    n,k=ids.shape; mask=np.arange(k)[None,:]<widths[:,None]; scale=np.maximum(ds[np.arange(n),widths-1],1e-12)[:,None] if local else s2
    w=np.exp(np.maximum(-ds/scale,-700))*mask; w/=w.sum(1,keepdims=True)
    return sp.csr_matrix((w[mask],(np.broadcast_to(np.arange(n)[:,None],ids.shape)[mask],ids[mask])),shape=(n,m))

def sensitivity(x,Z,stats,ids,widths):
    n,d=x.shape; order=sets(stats['scores'],max(1,min(d,60))); fs=order[max(0,len(order)-20):]
    if not len(fs): return np.zeros(n)
    V=x[:,fs]; mass=np.asarray(Z.sum(0)).ravel(); M=dense(Z.T@V)/np.maximum(mass[:,None],DELTA); denom=np.maximum(stats['variance'][fs],DELTA); out=np.zeros(n)
    for i in range(0,n,2048):
        j=min(n,i+2048); rows=np.arange(i,j); X=dense(V[i:j]); ix=ids[i:j]
        for p in range(ix.shape[1]):
            active=widths[rows]>p; rr=rows[active]; aa=ix[active,p]
            if not len(rr): continue
            w=np.asarray(Z[rr,aa]).ravel(); out[rr]+=w*np.sum((X[active]-M[aa])**2/denom,axis=1)
    return out

def bound_report(s,el,ed,reference=None):
    out={'epsilon_L':float(el),'epsilon_D':float(ed),'applicable':bool(np.isfinite(el) and np.isfinite(ed) and 0<=el<1 and 0<=ed<1)}
    if not out['applicable']: return out
    s=np.asarray(s); valid=np.isfinite(s)&(s>=0); out['valid_count']=int(valid.sum()); finite=np.isfinite(s)
    if not np.array_equal(valid,finite): out['applicable']=False; return out
    lower=s*(1-ed)/(1+el); upper=s*(1+ed)/(1-el)
    out['mean_interval_width']=float(np.mean((upper-lower)[valid])) if valid.any() else None
    if reference is not None:
        r=np.asarray(reference); common=valid&np.isfinite(r); out['coverage']=float(np.mean((r[common]>=lower[common]-1e-10)&(r[common]<=upper[common]+1e-10))) if common.any() else None
        if not np.array_equal(np.isfinite(r),valid): out['domain_matches_reference']=False; out['applicable']=False; return out
    for k in sorted(set([20,50,100]+[max(1,int(valid.sum()*f)) for f in (.05,.1,.2,.5)])):
        if k>=valid.sum(): continue
        chosen=sets(s,k); other=np.setdiff1d(np.flatnonzero(valid),chosen); gap=float(lower[other].min()-upper[chosen].max()); out[f'gap_{k}']=gap; out[f'certified_{k}']=bool(gap>1e-10)
        if reference is not None: out[f'violation_{k}']=bool(gap>1e-10 and set(chosen)!=set(sets(reference,k)))
    return out

def envelope(Z,S,ids,ds,widths,A,s2,scores,ref=None):
    # Analytical pairwise interval bound from maximum assigned radius per anchor.
    m=S.shape[0]; radius=np.zeros(m); mask=np.arange(ids.shape[1])[None,:]<widths[:,None]; np.maximum.at(radius,ids[mask],np.sqrt(ds[mask]))
    R=np.sqrt(dist(A,A)); pad=radius[:,None]+radius[None,:]; lo=np.exp(-((R+pad)**2)/s2); hi=np.exp(-(np.maximum(R-pad,0)**2)/s2)
    err=np.maximum(abs(S-lo),abs(S-hi)); mass=np.asarray(Z.sum(0)).ravel(); dl=np.asarray(Z@(lo@mass)).ravel(); de=np.asarray(Z@(err@mass)).ravel()
    ed=float(np.max(de/np.maximum(dl,1e-300))); el=float(np.max(np.divide(err,lo,out=np.full_like(err,np.inf),where=lo>0)))
    out=bound_report(scores,el,ed,ref); out.update(kind='analytical_anchor_radius_bound',requires_reference=False,min_S=float(S.min()),min_reference_degree_lower=float(dl.min()),floating_point_not_interval_arithmetic=True); return out

def verified_subspace(x,W,Wh,scores,ref):
    # Direct-reference numerical verification of the subspace assumption, not scalable certification.
    d=W.sum(1); dh=Wh.sum(1); ed=float(np.max(abs(dh-d)/d)); X=dense(x).astype(float); X-=X.mean(0)
    U,s,_=np.linalg.svd(X,full_matrices=False); keep=s>max(s[0]*1e-10 if len(s) else 0,1e-12); Q=U[:,keep]
    if not Q.shape[1]: return {'kind':'reference_subspace_numeric','applicable':False,'reason':'zero rank'}
    M=Q.T@(d[:,None]*Q-W@Q); Mh=Q.T@(dh[:,None]*Q-Wh@Q); M=(M+M.T)/2; Mh=(Mh+Mh.T)/2
    vals,V=eigh(M); tol=max(float(vals[-1])*1e-10,1e-12); positive=vals>tol
    if not positive.all(): return {'kind':'reference_subspace_numeric','applicable':False,'reason':'unresolved nullspace','rank':int(positive.sum())}
    H=V/np.sqrt(vals)[None,:]; E=H.T@Mh@H-np.eye(len(vals)); ev=eigh((E+E.T)/2,eigvals_only=True); el=float(np.max(abs(ev)))+1e-9
    result=bound_report(scores,el,ed+1e-9,ref); result.update(kind='reference_subspace_numeric',requires_reference=True,subspace_rank=Q.shape[1],surrogate_min_affinity=float(Wh.min()),min_surrogate_degree=float(dh.min()),floating_point_not_interval_arithmetic=True); return result

def sketch_cache(x,item,device,m,kmax,s2):
    start=time.perf_counter(); strategy=item.get('strategy','minibatch'); seed=item['seed']; folder=item.get('_graph_cache'); key=item.get('_data_hash')
    if not folder or not key or x.shape[0]>25000:
        A=anchors(x,m,strategy,seed); t=time.perf_counter(); ids,ds=knn(x,A,kmax,device); return A,ids,ds,t-start,time.perf_counter()-t,False
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);name=hashlib.sha256(f'{key}|{device}|{m}|{kmax}|{strategy}|{seed}'.encode()).hexdigest(); path=folder/f'{name}.joblib'
    with (folder/f'{name}.lock').open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if path.exists():
            A,ids,ds,lt,kt=joblib.load(path); return A,ids,ds,lt,kt,True
        A=anchors(x,m,strategy,seed);t=time.perf_counter(); ids,ds=knn(x,A,kmax,device);lt=t-start;kt=time.perf_counter()-t;tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');joblib.dump((A,ids,ds,lt,kt),tmp,compress=3);os.replace(tmp,path);return A,ids,ds,lt,kt,False

def graph_rank(x,item,device='cpu',cert=False):
    t0=time.perf_counter(); n,d=x.shape; meth=item['method']; seed=item['seed']; m=min(item.get('landmarks',256),n); q=min(item.get('rank',64),m); k0=min(item.get('k0',8),m); kmax=min(max(k0,item.get('kmax',20)),m); s2=sigma2(x,seed)*item.get('bandwidth_multiplier',1.)**2
    if meth in ('exact','exact_block','exact_dense'):
        return exact(x,s2,device,materialize=meth=='exact_dense',need_graph=cert)
    if meth in ('knn','self_tuned_knn'):
        k=min(k0+1,n); ix,ds=knn(x,x,k,device); r=np.repeat(np.arange(n),k); c=ix.ravel(); vv=ds.ravel(); mask=r!=c
        if meth=='self_tuned_knn':
            scale=np.sqrt(np.maximum(ds[:,-1],DELTA)); w=np.exp(-vv/np.maximum(scale[r]*scale[c],DELTA))
        else: w=np.exp(-vv/s2)
        W=sp.csr_matrix((w[mask],(r[mask],c[mask])),shape=(n,n)); W=(W+W.T)*.5; W.setdiag(1); W.eliminate_zeros(); res=matrix_score(x,W); res.update(runtime=time.perf_counter()-t0,graph_bytes=nbytes(W),history=[],bandwidth=s2)
        if cert: res['W']=W.toarray()
        return res
    t=time.perf_counter(); sketch_hit=False
    if meth=='nystrom': A=anchors(x,m,item.get('strategy','minibatch'),seed); lt=time.perf_counter()-t
    else: A,ids,ds,lt,kt,sketch_hit=sketch_cache(x,item,device,m,kmax,s2)
    m=len(A); q=min(q,m); k0=min(k0,m); kmax=min(kmax,m); timing={'landmarks':lt}; t=time.perf_counter(); truncated=meth in ('clfs','clfs_fixed','clfs_random','clfs_global','clfs_uniform'); needs_spectral=truncated or meth in ('nystrom','clfs_nonnegative'); F=np.empty((m,0)); S=np.eye(m); D=B=None
    if needs_spectral or meth in ('rep_knn_adapt','structural_adapt','gravity_adapt','dispersion_adapt'):
        D=dist(A,A,device); B=np.exp(-D/s2)
    if needs_spectral:
        vals,U=eigh(B); order=np.argsort(vals)[::-1][:q]; vals=vals[order]; U=U[:,order]; keep=vals>max(vals[0]*1e-10,DELTA); F=U[:,keep]*np.sqrt(vals[keep]); S=F@F.T
    timing['spectral']=time.perf_counter()-t
    if meth=='nystrom':
        F=U[:,keep]/np.sqrt(vals[keep]); H=np.empty((n,F.shape[1]),np.float64); t=time.perf_counter()
        nearids=np.empty(n,np.int32); neards=np.empty(n)
        for i,Dblock in distance_blocks(x,A,device):
            H[i:i+len(Dblock)]=np.exp(-Dblock/s2)@F; nearids[i:i+len(Dblock)]=Dblock.argmin(1); neards[i:i+len(Dblock)]=Dblock.min(1)
        timing['kernel']=time.perf_counter()-t; t=time.perf_counter(); res=factor_h_score(x,H); timing['scoring']=time.perf_counter()-t; res.update(runtime=time.perf_counter()-t0,graph_bytes=H.nbytes+F.nbytes,history=[],timing=timing,bandwidth=s2,effective_landmarks=m,effective_rank=int(F.shape[1]))
        if n<=25000: res['nearest_anchor']=nearids; res['nearest_dist2']=neards
        if cert: res['W']=H@H.T
        return res
    timing['kernel']=kt; widths=np.full(n,k0,np.int32); rng=np.random.default_rng(seed); hist=[]; prev=None; scoring=refining=0.; refpol=item.get('refinement','sensitivity'); local=meth!='clfs_global'
    if meth in ('anchor','anchor_adaptive','bipartite_adapt'): S=np.eye(m)
    if meth=='clfs_nonnegative': S=np.maximum(S,0) # explicitly modified CLFS, no longer rank-q
    if meth in ('rep_knn_adapt','structural_adapt','gravity_adapt','dispersion_adapt'):
        # Graph-constructor adaptations, NOT reproductions of the named clustering papers.
        masses=np.bincount(ids[:,0],minlength=m).astype(float); radii=np.zeros(m); np.maximum.at(radii,ids[:,0],np.sqrt(ds[:,0])); k=min(8,m); nn=np.argsort(D,axis=1)[:,:k]; mask=np.zeros((m,m),bool); mask[np.arange(m)[:,None],nn]=True; mask|=mask.T
        if meth=='rep_knn_adapt': S=B*mask
        elif meth=='structural_adapt': S=np.exp(-D/np.maximum((radii[:,None]+radii[None,:])**2+s2,DELTA))*mask
        elif meth=='gravity_adapt': S=(np.sqrt((masses[:,None]+1)*(masses[None,:]+1))/(1+D/s2))*mask; S/=max(S.max(),DELTA)
        else: S=np.exp(-D/np.maximum(radii[:,None]**2+radii[None,:]**2+s2*.1,DELTA))*mask
        np.fill_diagonal(S,1.)
    static=meth in ('anchor','clfs_fixed','clfs_nonnegative','bipartite_adapt','rep_knn_adapt','structural_adapt','gravity_adapt','dispersion_adapt'); global_refine=meth=='clfs_uniform'; refpol='random' if meth=='clfs_random' else refpol
    for iteration in range(1+max(0,int(np.ceil((kmax-k0)/4))*4)):
        t=time.perf_counter(); Z=assign(ids,ds,widths,m,s2,local); K=np.diag(1/np.maximum(np.asarray(Z.sum(0)).ravel(),DELTA)) if meth=='bipartite_adapt' else S; res=factor_score(x,Z,F=F,device=device) if truncated else factor_score(x,Z,S=K,device=device); scoring+=time.perf_counter()-t; scores=res['scores']; ok=np.isfinite(scores)&np.isfinite(prev) if prev is not None else np.zeros(len(scores),bool); change=float(np.max(abs(scores[ok]-prev[ok]))) if ok.any() else None; overlap=None if prev is None else len(set(sets(scores,50))&set(sets(prev,50)))/max(1,len(set(sets(scores,50))|set(sets(prev,50))))
        hist.append(dict(iteration=iteration,nnz=int(Z.nnz),mean_width=float(widths.mean()),score_change=change,stability=overlap,scores=scores.copy()))
        elig=np.flatnonzero(widths<kmax)
        if static or not len(elig) or (change is not None and change<=item.get('tolerance',.005) and overlap==1.): break
        t=time.perf_counter()
        if global_refine: selected=elig
        else:
            if refpol=='random': priority=rng.random(n)
            elif refpol=='distance': priority=ds[:,0]
            elif refpol=='residual': priority=ds[np.arange(n),widths-1]
            else: priority=sensitivity(x,Z,res,ids,widths)
            count=min(len(elig),max(1,int(n*.25))); selected=elig[np.argsort(priority[elig],kind='stable')[-count:]]
        prev=scores.copy(); widths[selected]=np.minimum(widths[selected]+4,kmax); refining+=time.perf_counter()-t
    timing.update(scoring=scoring,refinement=refining); res.update(runtime=time.perf_counter()-t0,graph_bytes=nbytes(Z)+K.nbytes+F.nbytes,factor_representation_bytes=nbytes(Z)+(F.nbytes if truncated else K.nbytes),candidate_buffer_bytes=ids.nbytes+ds.nbytes,history=hist,timing=timing,bandwidth=s2,nnz=int(Z.nnz),min_S=float(K.min()),mean_width=float(widths.mean()),effective_landmarks=m,truncation_rank=int(F.shape[1]),correction_is_truncated=bool(meth not in ('anchor','anchor_adaptive','clfs_nonnegative','bipartite_adapt','rep_knn_adapt','structural_adapt','gravity_adapt','dispersion_adapt')),sketch_cache_hit=sketch_hit,logical_component_runtime=float(sum(timing.values())))
    if n<=25000: res['nearest_anchor']=ids[:,0].copy(); res['nearest_dist2']=ds[:,0].copy()
    res['landmark_fit_pool']=min(n,50000) if item.get('strategy','minibatch') in ('minibatch','minibatch_random') else n
    if cert:
        res['W']=np.asarray((Z@K)@Z.T); res['envelope']=envelope(Z,K,ids,ds,widths,A,s2,res['scores']);
    return res
CLFS_V3_EMBED_2_END
if [[ -f "$SRC/v2_core_snapshot.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/v2_core_snapshot.py"; then echo "[ERROR] Existing V3 release source differs: $SRC/v2_core_snapshot.py" >&2; rm -f "$TMP"; exit 3; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/v2_core_snapshot.py"; fi
TMP="$SRC/.clfs_v3.py.install.$$"
cat > "$TMP" <<'CLFS_V3_EMBED_3_END'
#!/usr/bin/env python3
"""Resumable, fully local CLFS V3 study. All outputs live under CLFS_ROOT/V3."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import sys,json,time,hashlib,sqlite3,argparse,traceback,threading,platform,itertools,fcntl,gc,warnings,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed,wait,FIRST_COMPLETED
import multiprocessing as mp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import wilcoxon,friedmanchisquare
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,normalized_mutual_info_score,adjusted_rand_score,hamming_loss
import psutil
import data_v3 as data
from core_v3 import run_rank,interval_certificate,metrics,sets,sync,sigma2,exact
ROOT=data.ROOT; OUT=ROOT/'V3'; RESULTS=OUT/'results'; ARR=OUT/'arrays'; REF=OUT/'reference_cache'; REPORT=OUT/'reports'; DB=OUT/'queue.sqlite'; VERSION='3.0.0';
for p in (RESULTS,ARR,REF,REPORT):p.mkdir(parents=True,exist_ok=True)
BASE=dict(m=256,q=64,k0=8,kmax=20,temp=.15,nmf_steps=50,steps=4,probes=12000,gate=.00001,se_multiplier=1.,target_bandwidth=1.,strategy='minibatch',assignment='softmax')
TUNE=[{},*({'m':m,'q':q} for m,q in [(64,16),(128,32),(512,128),(256,16),(256,32),(256,128),(512,64)]),*({'temp':t} for t in [.03,.1,.3,1.]),*({'k0':k} for k in [4,12,16]),{'m':512,'q':128,'temp':.1,'k0':12},*({'assignment':'kernel_nnls','k0':k} for k in [4,8,12,16]),{'assignment':'kernel_nnls','m':512,'q':128,'k0':8}]
MAIN=['nystrom','v2_anchor','v2_fixed','v2_nonnegative','v2_clfs','v3_full','v3_clipped','v3_rbf_factor','v3_nmf','v3_adaptive']
LARGE=['554','40996','40923','40927','23517','covertype','rcv1','synthetic'];
def log(s):print(time.strftime('[%H:%M:%S]'),s,flush=True)
def sanitize(v):
    if isinstance(v,dict):return {str(k):sanitize(w) for k,w in v.items()}
    if isinstance(v,(list,tuple)):return [sanitize(w) for w in v]
    if isinstance(v,np.ndarray):return sanitize(v.tolist())
    if isinstance(v,np.generic):return sanitize(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v

def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(sanitize(v),indent=2,allow_nan=False));os.replace(t,p)
def key(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]
def conn():
    db=sqlite3.connect(DB,timeout=60);db.execute('pragma journal_mode=WAL');db.execute('create table if not exists jobs(id text primary key,profile text,stage text,cfg text,state text,error text,started real,finished real)');db.commit();return db

def datasets():
    p=ROOT/'reports/dataset_manifest.json';ids=json.loads(p.read_text())['resolved_cc18_data_ids'] if p.exists() else [x.name for x in (data.DATA/'openml').glob('*') if x.is_dir() and x.name.isdigit() and (x/'data.arff').exists()];return sorted(set(map(str,ids)),key=int)
def split():
    ids=datasets();ids=sorted(ids,key=lambda x:key(['CLFS_V3_preregistered_split',x])); k=min(12,max(1,len(ids)//5));return ids[:k],ids[k:]
def job(stage,ds,method,seed,**kw):return BASE|dict(version=VERSION,stage=stage,dataset=str(ds),method=method,seed=seed,n=2500,d=64)|kw

def plan(profile,phase,chosen=None):
    if profile=='smoke':
        A=[];tiny=dict(n=160,d=20,m=24,q=8,k0=4,kmax=8,nmf_steps=10,probes=1024,steps=2)
        for meth in MAIN+['exact_dense','exact_block']:A.append(job('V31','synthetic',meth,17,**tiny))
        for frac in [0.,.2,1.]:A.append(job('V33','synthetic','v3_nmf',17,**tiny,cert_m=8,bins=1,cert_fraction=frac,cert_exact_all=frac==1.))
        for meth in ['v3_nmf','v3_adaptive','variance','all','nystrom']:A.append(job('V35','synthetic',meth,17,**tiny,downstream=True))
        for pol in ['random','distance','sensitivity']:A.append(job('V32','synthetic','v3_adaptive',18,**tiny,policy=pol,gated=pol!='random'))
        A.append(job('V37','synthetic','v3_nmf',18,**tiny,scaling=True)); A.append(job('V38','synthetic','v3_nmf',18,**tiny,budget_per_row=256))
        A.append(job('V31','synthetic','v3_nmf',20,**tiny,assignment='kernel_nnls')); A.append(job('V34','synthetic','legacy_exact_dense',17,**tiny)); A.append(job('V34','synthetic','legacy_exact_block',17,**tiny)); A.append(job('V36','synthetic','v3_adaptive',17,**tiny,noise='gaussian',noise_level=.3));A.append(job('V36','synthetic','v3_nmf',19,**tiny,sparse_test=True));A.append(job('V39','synthetic','v3_nmf',20,**tiny,target_bandwidth=.5));return A
    tune,confirm=split()
    if len(tune)<1 or len(confirm)<1:raise RuntimeError('Need at least two local OpenML datasets for disjoint V3 tuning and confirmation')
    A=[]
    if phase=='tune':
        for ds,seed,(i,opts) in itertools.product(tune,[10101,10102,10103],enumerate(TUNE)):
            A.append(job('TUNE',ds,'v3_nmf',seed,**opts,tune_config=i,n=2000))
        return A
    if chosen is None:raise RuntimeError('Run tune and freeze validation choice before confirmation')
    cfg={k:chosen[k] for k in BASE if k in chosen}; sub=confirm[:12]; seeds=[31001,31002,31003,31004,31005]; seed3=seeds[:3]
    def add(st,ds,m,seed,**kw):
        # V2 fixed parameters retained; selected V3 parameters used only for V3 and matched-budget runs.
        opts=cfg if m.startswith('v3_') else {}
        A.append(job(st,ds,m,seed,**(opts|kw)))
    for ds,m,seed in itertools.product(confirm,MAIN,seeds):add('V31',ds,m,seed)
    for ds,seed in itertools.product(sub[:8],seeds):
        for policy,gated in [('sensitivity',True),('random',True),('distance',True),('sensitivity',False)]:add('V32',ds,'v3_adaptive',seed,policy=policy,gated=gated)
        add('V32',ds,'v3_nmf',seed)
    for ds,seed,m,frac in itertools.product(sub[:6],seed3,['v3_nmf','v3_adaptive','nystrom'],[0.,.02,.2]):add('V33',ds,m,seed,n=1000,cert_m=64,bins=2,cert_fraction=frac)
    for ds,seed,m in itertools.product(sub[:4],seed3,['v3_nmf','v3_adaptive','nystrom']):add('V33',ds,m,seed,n=500,cert_m=16,bins=1,cert_fraction=1.,cert_exact_all=True)
    for ds,seed in itertools.product(sub,seed3):
        for m in ['exact_dense','exact_block','legacy_exact_dense','legacy_exact_block']:add('V34',ds,m,seed,n=1500)
    for ds,m,seed in itertools.product(sub,['all','random','variance','exact_block','nystrom','v2_anchor','v2_nonnegative','v3_nmf','v3_adaptive'],seeds):add('V35',ds,m,seed,downstream=True)
    if (data.DATA/'large/rcv1/X.npz').exists():
        for m,seed in itertools.product(['all','variance','nystrom','v2_nonnegative','v3_nmf','v3_adaptive'],seed3):add('V35','rcv1',m,seed,n=5000,downstream=True,multilabel=True)
    # New seeds and fixed perturbation grid. Exact reference is on perturbed geometry; clean agreement separately recorded.
    for geom,l,m,seed in itertools.product(['density','anisotropic','moons','outliers'],[0.,.5,1.],['nystrom','v2_nonnegative','v3_nmf','v3_adaptive'],seed3):add('V36','synthetic',m,seed,n=2000,geometry=geom,severity=l)
    for d,m,seed in itertools.product([16,64,256,1024,4096],['nystrom','v2_nonnegative','v3_nmf','v3_adaptive'],seed3):add('V36','synthetic',m,seed,n=1500,d=d)
    for ds,noise,l,m,seed in itertools.product(sub[:4],['gaussian','irrelevant'],[.1,.5],['nystrom','v2_nonnegative','v3_nmf','v3_adaptive'],seed3):add('V36',ds,m,seed,n=1500,noise=noise,noise_level=l)
    for ds,ratio,m,seed in itertools.product(['synthetic']+sub[:4],[1,5,10,50],['nystrom','v2_nonnegative','v3_nmf','v3_adaptive'],seed3):add('V36',ds,m,seed,n=2000,imbalance=ratio,downstream=True)
    for ds,n,m,seed in itertools.product(LARGE,[2500,10000,50000,250000,0],['exact_dense','exact_block','nystrom','v2_anchor','v2_nonnegative','v3_nmf','v3_adaptive'],seed3[:2]):
        if ds=='synthetic' and n==0:continue
        add('V37',ds,m,seed,n=n,d=64,scaling=True)
    for ds,n,b,m,seed in itertools.product(['554','covertype','rcv1','synthetic'],[2500,10000,50000],[64,128,256,512],['nystrom','v3_nmf','v3_adaptive'],seed3[:2]):add('V38',ds,m,seed,n=n,budget_per_row=b,scaling=True)
    # Fixed target kernel, sensitivity of assignment temperature plus target bandwidth on explicit separate references.
    for ds,m,seed,bw in itertools.product(sub[:4],['nystrom','v3_nmf','v3_adaptive'],seed3,[.5,1.,2.]):add('V39',ds,m,seed,target_bandwidth=bw,n=1500)
    return A

def initialize(profile,phase,chosen=None):
    rows=plan(profile,phase,chosen); db=conn()
    for c in rows:
        c=c|dict(profile=profile); db.execute('insert or ignore into jobs(id,profile,stage,cfg,state) values(?,?,?,?,?)',(key(c),profile,c['stage'],json.dumps(c,sort_keys=True),'pending'))
    db.commit();atomic(REPORT/f'plan_{profile}_{phase}.json',rows);log(f'{profile} {phase}: {len(rows)} configurations')
    if profile=='full':
        t,h=split();atomic(REPORT/'dataset_split.json',dict(tuning=t,confirmation=h,warning='V2 results were already inspected; V3 validation/confirmation separation is new, not an external blind benchmark.'))

def freeze():
    p=REPORT/'frozen_config.json'
    if p.exists():log(f'Existing frozen config retained: {p}');return json.loads(p.read_text())
    db=conn();states=db.execute("select state,count(*) from jobs where profile='full' and stage='TUNE' group by state").fetchall();log(f'Tuning states: {states}')
    if not states or any(s in ('pending','running') for s,_ in states):raise RuntimeError('Tuning incomplete')
    rows=[]
    for (i,) in db.execute("select id from jobs where profile='full' and stage='TUNE' and state='done'"):
        r=json.loads((RESULTS/f'{i}.json').read_text());rows.append(r)
    df=pd.DataFrame(rows);tune,_=split(); expected=len(tune)*3
    if df.empty:raise RuntimeError('No tuning successes')
    df=df.dropna(subset=['spearman','jaccard_frac_0.2']);g=df.groupby('tune_config').agg(runs=('run_id','size'),jaccard=('jaccard_frac_0.2','mean'),rho=('spearman','mean'),bytes=('stored_graph_bytes','mean')).reset_index();g['coverage']=g.runs/expected;g['penalized_jaccard']=g.jaccard*g.coverage;g['penalized_rho']=g.rho*g.coverage-(1-g.coverage);g=g.sort_values(['penalized_jaccard','penalized_rho','bytes'],ascending=[False,False,True]);g.to_csv(REPORT/'tuning_summary.csv',index=False);g=g[g.coverage>=.8]
    if g.empty:raise RuntimeError('No configuration with >=80% finite tuning coverage; inspect failures rather than silently selecting a broken method')
    i=int(g.iloc[0].tune_config);chosen=BASE|TUNE[i]|dict(tune_config=i,validation_runs=expected,validation_successes=int(g.iloc[0].runs),validation_selection='mean Jaccard with missing/failed runs assigned zero; tie: penalized Spearman then storage; >=80% finite coverage');atomic(p,chosen);log(f'FROZEN: {chosen}');return chosen

class Skip(Exception):pass
class Monitor:
    def __init__(self):self.p=psutil.Process();self.baseline=self.p.memory_info().rss;self.peak=self.baseline;self.stop=threading.Event()
    def loop(self):
        while not self.stop.wait(.01):self.peak=max(self.peak,self.p.memory_info().rss)
    def __enter__(self):self.th=threading.Thread(target=self.loop,daemon=True);self.th.start();return self
    def __exit__(self,*_):self.peak=max(self.peak,self.p.memory_info().rss);self.stop.set();self.th.join()

def backend(request,x):
    if request=='cpu' or sp.issparse(x):return 'cpu'
    try:
        import torch
        if torch.cuda.is_available():return 'cuda'
    except ImportError:pass
    if request=='cuda':raise RuntimeError('CUDA requested but unavailable')
    return 'cpu'

def warm(device):
    if device=='cuda':
        import torch
        z=torch.ones((16,16),dtype=torch.float64,device='cuda');z@z;del z;torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()

def reference(x,c,device):
    if x.shape[0]>10000 or x.shape[0]**2*x.shape[1]>35_000_000_000:return None
    h=hashlib.sha256(str(x.shape).encode());arrays=(x.data,x.indices,x.indptr) if sp.issparse(x) else (x,)
    for a in arrays:h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    k=key([VERSION,h.hexdigest(),c['seed'],float(c.get('target_bandwidth',1.)),device]);p=REF/f'{k}.npy'
    with (REF/f'{k}.lock').open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if p.exists():return np.load(p,allow_pickle=False)
        s=exact(x,sigma2(x,c['seed'])*c.get('target_bandwidth',1.)**2,device)['scores'];t=p.with_suffix(f'.{os.getpid()}.tmp.npy');np.save(t,s);os.replace(t,p);return s

def sample(c):
    # V2-compatible sample semantics; scaling jobs never silently truncate a request.
    ds=c['dataset']; cfg=c.copy();cfg['stage']='E06' if c.get('scaling') else 'E09' if 'imbalance' in c else 'V3';
    if ds!='synthetic':
        if ds not in ('covertype','rcv1') and not (data.DATA/'openml'/ds/'data.arff').exists() and not (data.LEGACY_RAW/f'{ds}.joblib').exists():raise Skip('dataset unavailable locally')
        if ds=='covertype' and not (data.DATA/'large/covertype/data.npz').exists():raise Skip('dataset unavailable locally')
        if ds=='rcv1' and not (data.DATA/'large/rcv1/X.npz').exists():raise Skip('dataset unavailable locally')
    x,y,reason=data.sample(cfg)
    if reason:raise Skip(reason)
    if x.shape[0]<8:raise Skip('fewer than eight observations')
    return x,y

def perturb(x,c):
    l=c.get('noise_level',0.);mode=c.get('noise');rng=np.random.default_rng(c['seed']+719)
    if not l:return x
    if sp.issparse(x):
        if x.shape[0]*x.shape[1]>20_000_000:raise Skip('declared dense perturbation work cap')
        x=x.toarray()
    if mode=='gaussian':return x+rng.normal(scale=l,size=x.shape)
    if mode=='irrelevant':return np.column_stack([x,rng.normal(size=(len(x),max(1,int(x.shape[1]*l))))])
    return x

def budget(c,n):
    c=c.copy();B=int(c['budget_per_row']*n);m=min(c['m'],n);c['budget_bytes']=B
    if c['method']=='nystrom':
        q=min(c['q'],B//(8*n))
        if q<1:raise Skip('budget cannot hold rank one')
        c['q']=int(q)
    else:
        # CSR float64 values, int32 indices, indptr; cap ALL rows at kmax.
        for k in range(min(c['kmax'] if c['method']=='v3_adaptive' else c['k0'],m),0,-1):
            q=min(c['q'],(B-12*n*k-4*(n+1))//(8*m))
            if q>=1: c.update(q=int(q),kmax=int(k),k0=min(c['k0'],int(k)));break
        else:raise Skip('budget cannot hold one nonzero per row and positive factor')
    return c

def measure(x,c,device):
    warm(device);gc.collect();sync(device)
    with Monitor() as mon:
        t=time.perf_counter();r=run_rank(x,c,device);sync(device);wall=time.perf_counter()-t
        gpu={}
        if device=='cuda':
            import torch
            gpu=dict(peak_vram_bytes=int(torch.cuda.max_memory_allocated()),peak_reserved_vram_bytes=int(torch.cuda.max_memory_reserved()))
    r.update(runtime_method=wall,peak_rss_bytes=mon.peak,baseline_rss_bytes=mon.baseline,peak_rss_increment_bytes=max(0,mon.peak-mon.baseline),**gpu);return r

def eval_downstream(raw,y,c,requested):
    if c.get('multilabel'):
        X,Y=data.real('rcv1');rng=np.random.default_rng(c['seed']);n=c['n'];tr=rng.choice(23149,min(n,23149),False);te=rng.choice(np.arange(23149,X.shape[0]),min(n,X.shape[0]-23149),False); A,B=data.preprocess(X[tr],X[te]);Ytr=Y[tr].tocsr();Yte=Y[te].tocsr(); good=np.flatnonzero((np.asarray(Ytr.sum(0)).ravel()>0)&(np.asarray(Ytr.sum(0)).ravel()<len(tr)));Ytr=Ytr[:,good];Yte=Yte[:,good];dev='cpu'; ytr=Ytr;yte=Yte
    else:
        if sp.issparse(y):raise Skip('multilabel requires dedicated protocol')
        y=np.asarray(y).ravel();rng=np.random.default_rng(c['seed']+500); tr=[];te=[]
        for label in np.unique(y):
            ids=rng.permutation(np.flatnonzero(y==label))
            if len(ids)<2:continue
            k=min(len(ids)-1,max(1,int(round(len(ids)*.25))));te.extend(ids[:k]);tr.extend(ids[k:])
        tr=rng.permutation(tr);te=rng.permutation(te);ytr=y[tr];yte=y[te]
        if len(np.unique(ytr))<2:raise Skip('not enough classes for held-out protocol')
        A,B=data.preprocess(data.take(raw,tr),data.take(raw,te));dev=backend(requested,A)
    rankX=A if c['method']!='variance' or c.get('multilabel') else data.preprocess(data.take(raw,tr),scale=False)[0]
    if rankX.shape[1]!=A.shape[1]:raise ValueError('variance feature domain mismatch')
    r=measure(rankX,c,dev);s=r['scores']; out=[]; fractions=[1.] if c['method']=='all' else [.1,.25,.5,.75]
    for f in fractions:
        k=max(1,int(A.shape[1]*f));ix=sets(s,k)
        if not len(ix):continue
        AT=A[:,ix];BT=B[:,ix]
        if c.get('multilabel'):
            model=OneVsRestClassifier(LogisticRegression(max_iter=300,solver='liblinear',random_state=c['seed']),n_jobs=1);model.fit(AT,ytr);p=model.predict(BT);out.append(dict(classifier='ovr_logistic',fraction=f,selected=len(ix),macro_f1=f1_score(yte,p,average='macro',zero_division=0),micro_f1=f1_score(yte,p,average='micro',zero_division=0),hamming_loss=hamming_loss(yte,p)));continue
        lab,cnt=np.unique(ytr,return_counts=True);minor=lab[cnt.argmin()];mask=yte==minor
        for name,model in [('logistic',LogisticRegression(max_iter=1000,random_state=c['seed'])),('random_forest',RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=c['seed'])),('knn5',KNeighborsClassifier(n_neighbors=min(5,len(tr)),n_jobs=1))]:
            t=time.perf_counter();model.fit(AT,ytr);p=model.predict(BT);out.append(dict(classifier=name,fraction=f,selected=len(ix),accuracy=accuracy_score(yte,p),macro_f1=f1_score(yte,p,average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(yte,p),minority_recall=float(np.mean(p[mask]==minor)) if mask.any() else None,fit_predict_seconds=time.perf_counter()-t))
        km=KMeans(n_clusters=len(lab),n_init=10,random_state=c['seed']).fit(AT);p=km.predict(BT);_,a=np.unique(yte,return_inverse=True);_,b=np.unique(p,return_inverse=True);mat=np.zeros((a.max()+1,b.max()+1),int);np.add.at(mat,(a,b),1);i,j=linear_sum_assignment(-mat);out.append(dict(classifier='kmeans',fraction=f,selected=len(ix),cluster_accuracy=float(mat[i,j].sum()/len(te)),nmi=normalized_mutual_info_score(yte,p),ari=adjusted_rand_score(yte,p)))
    r.update(downstream=out,n_train=len(tr),n_test=len(te),n_features=A.shape[1],n_actual=len(tr)+len(te),device=dev)
    if 'imbalance' in c and c['method'] not in ('all','random','variance'):
        ref=reference(A,c,dev)
        if ref is not None:r.update(metrics(ref,s))
    return r

def execute(c,requested):
    rid=key(c);base=c|dict(run_id=rid,status='done',requested_device=requested);t=time.perf_counter()
    try:
        if c.get('multilabel'):raw=y=None
        else:raw,y=sample(c)
        if c.get('downstream'):r=eval_downstream(raw,y,c,requested)
        else:
            x,_=data.preprocess(raw);x0=x;x=perturb(x,c)
            if c.get('sparse_test'):x=sp.csr_matrix(x)
            n,d=x.shape;dev=backend(requested,x);base.update(n_actual=n,n_features=d,device=dev,sparse=bool(sp.issparse(x)))
            if c['method']=='exact_dense' and n>2500:raise Skip('dense reference cap 2500')
            if c['method'].startswith('exact') and (n>25000 or n*n*d>35_000_000_000):raise Skip('quadratic reference work cap')
            cfg=budget(c,n) if c.get('budget_per_row') else c.copy();base.update(effective_m=min(n,cfg['m']),effective_q=cfg['q'],effective_k0=cfg['k0'],effective_kmax=cfg['kmax'])
            r=measure(x,cfg,dev)
            if 'budget_bytes' in cfg:r.update(budget_bytes=cfg['budget_bytes'],within_budget=r['stored_graph_bytes']<=cfg['budget_bytes'])
            # Runtime/memory captured before reference calculation. Large runs have no reference metric if beyond cap.
            ref=reference(x,cfg,dev)
            if ref is not None:
                r.update(metrics(ref,r['scores']))
                if 'initial_scores' in r:
                    ini=metrics(ref,r['initial_scores']);r.update(initial_spearman=ini.get('spearman'),initial_jaccard=ini.get('jaccard_frac_0.2'))
                    if ini.get('spearman') is not None and r.get('spearman') is not None:r['delta_spearman']=r['spearman']-ini['spearman']
            if c.get('noise'):
                clean=reference(x0,cfg,dev)
                if clean is not None:r.update({'clean_'+k:v for k,v in metrics(clean,r['scores'][:x0.shape[1]]).items()})
            if 'cert_fraction' in c:r.update(interval_certificate(x,r['scores'],r['bandwidth'],cfg,dev,ref))
            if c['stage']=='V34':
                r['exact_reference_max_abs']=float(np.nanmax(np.abs(ref-r['scores']))) if ref is not None and np.isfinite(ref).any() else None
        arrays={k:r.pop(k) for k in ['scores','initial_scores','interval_lower','interval_upper'] if k in r};p=ARR/f'{rid}.npz';tmp=p.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,p)
        for k in ['degree','variance','mean','energy','W','nearest_anchor','nearest_dist2']:r.pop(k,None)
        # Old V2 history contains score vectors; avoid huge redundant JSON.
        if isinstance(r.get('history'),list):r['history']=[{k:v for k,v in h.items() if k!='scores'} for h in r['history']]
        base.update(r,array_file=str(p.relative_to(OUT)),wall_total_seconds=time.perf_counter()-t)
    except Skip as e:base.update(status='skipped',reason=str(e))
    except Exception as e:base.update(status='failed',reason=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
    atomic(RESULTS/f'{rid}.json',base);return rid,base['status'],base.get('reason','')

def status(profile):
    db=conn();print('\n=== V3 STATUS',profile,'===',flush=True)
    for stage,state,count in db.execute('select stage,state,count(*) from jobs where profile=? group by stage,state order by stage,state',(profile,)):print(f'{stage:8} {state:9} {count:6}',flush=True)
    print('FAILURE / SKIP SUMMARY',flush=True)
    for count,err in db.execute("select count(*),error from jobs where profile=? and state in ('failed','skipped') group by error order by count(*) desc",(profile,)):print(f'{count:5} | {err}',flush=True)

def run(profile,phase,workers,device,stages=None):
    # Single coordinator per project; interruption leaves resumable running records.
    with (OUT/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);db=conn(); q='profile=?';args=[profile]
        if phase=='tune':q+=" and stage='TUNE'"
        elif phase=='confirm':q+=" and stage not in ('TUNE','V37','V38')"
        elif phase=='scale':q+=" and stage in ('V37','V38')"
        if stages:
            vals=stages.split(',');q+=' and stage in ('+','.join('?'*len(vals))+')';args+=vals
        db.execute(f"update jobs set state='pending',error=null where {q} and state='running'",args);db.commit();todo=db.execute(f"select id,cfg from jobs where {q} and state='pending' order by stage,id",args).fetchall();log(f'{phase}: {len(todo)} pending jobs; workers={workers}; requested_device={device}')
        if not todo:status(profile);return
        fresh=phase=='scale'; workers=1 if fresh else workers;ctx=mp.get_context('spawn');opts=dict(max_workers=workers,mp_context=ctx)
        if fresh:opts['max_tasks_per_child']=1
        count=0;idx=0;pool=ProcessPoolExecutor(**opts);active={}
        try:
            while idx<len(todo) or active:
                while idx<len(todo) and len(active)<workers:
                    rid,cfg=todo[idx];idx+=1;c=json.loads(cfg);p=RESULTS/f'{rid}.json'
                    if p.exists():
                        r=json.loads(p.read_text())
                        if r.get('status')=='done':db.execute("update jobs set state='done',error=null,finished=? where id=?",(time.time(),rid));db.commit();count+=1;continue
                    db.execute("update jobs set state='running',started=? where id=?",(time.time(),rid));db.commit();f=pool.submit(execute,c,device);active[f]=(rid,c)
                if not active:continue
                ready,_=wait(active,return_when=FIRST_COMPLETED)
                for f in ready:
                    rid,c=active.pop(f)
                    try:_,state,error=f.result()
                    except Exception as e:
                        # Infrastructure failures are not numerical results; stop without touching other completed jobs.
                        db.execute("update jobs set state='failed',finished=?,error=? where id=?",(time.time(),f'worker exception: {e}',rid));db.commit();raise
                    db.execute('update jobs set state=?,error=?,finished=? where id=?',(state,error,time.time(),rid));db.commit();count+=1;log(f'{count}/{len(todo)} | {c["stage"]} | {c["dataset"]} | {c["method"]} | {state} | {error}')
        finally:pool.shutdown(wait=True,cancel_futures=True)
        status(profile)

def bootstrap(a,seed=182):
    a=np.asarray(a,float);rng=np.random.default_rng(seed)
    if len(a)==0:return np.nan,np.nan
    draw=rng.choice(a,(3000,len(a)),replace=True).mean(1);return tuple(np.quantile(draw,[.025,.975]))

def holm(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan);ix=np.flatnonzero(np.isfinite(p));ix=ix[np.argsort(p[ix])];v=0.
    for j,i in enumerate(ix):v=max(v,(len(ix)-j)*p[i]);out[i]=min(1,v)
    return out

def paired(frame,metric,unit,base='v3_adaptive'):
    if metric not in frame or 'method' not in frame:return []
    f=frame.dropna(subset=[metric]);out=[]
    if f.empty:return out
    for other in sorted(set(f.method)-{base}):
        a=f[f.method==base].groupby(unit,dropna=False)[metric].mean();b=f[f.method==other].groupby(unit,dropna=False)[metric].mean();z=pd.concat([a,b],axis=1,keys=['a','b']).dropna()
        if z.empty:continue
        diff=z.a-z.b; ds=diff.groupby(level=0).mean().to_numpy();lo,hi=bootstrap(ds);p=float(wilcoxon(ds).pvalue) if np.any(ds!=0) else 1.
        out.append(dict(metric=metric,base=base,other=other,matched_pairs=len(z),datasets=len(ds),mean_delta=ds.mean(),median_delta=np.median(ds),ci95_low=lo,ci95_high=hi,wins=int((ds>0).sum()),ties=int((ds==0).sum()),losses=int((ds<0).sum()),p=p))
    if out:
        for r,v in zip(out,holm([r['p'] for r in out])):r['p_holm']=v
    return out

def collect(profile):
    db=conn();out=[];ds=[];hist=[]
    for rid,state,cfg,error in db.execute('select id,state,cfg,error from jobs where profile=?',(profile,)):
        p=RESULTS/f'{rid}.json';r=json.loads(p.read_text()) if p.exists() else json.loads(cfg)|dict(run_id=rid,status=state,reason=error)
        if r.get('status')!=state:r['status']=state;r['reason']=error
        base={k:v for k,v in r.items() if not isinstance(v,(list,dict)) and k!='traceback'}
        for k,v in r.get('timing',{}).items():base['timing_'+k]=v
        out.append(base)
        for x in (r['downstream'] if isinstance(r.get('downstream'), list) else []):
            if isinstance(x, dict): ds.append(base|x)
        for h in (r['history'] if isinstance(r.get('history'), list) else []):
            if isinstance(h, dict): hist.append(base|h)
    return pd.DataFrame(out),pd.DataFrame(ds),pd.DataFrame(hist)

def group_mean(f,keys,metrics_list):
    keys=[k for k in keys if k in f];metrics_list=[k for k in metrics_list if k in f and pd.api.types.is_numeric_dtype(f[k])]
    if f.empty or not keys or not metrics_list:return pd.DataFrame()
    return f.groupby(keys,dropna=False)[metrics_list].agg(['mean','median','std','count']).reset_index()

def plots(folder,run,down):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    bg='#FAF8F2';plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':'#FFFEF9','font.size':12,'axes.labelsize':13,'axes.titlesize':15,'axes.edgecolor':'black','text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':bg,'pdf.fonttype':42}); cmap=plt.get_cmap('viridis')
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/f'{name}.pdf',bbox_inches='tight');fig.savefig(folder/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
    def bar(f,col,name,title):
        if f.empty or col not in f:return
        g=f.groupby(['dataset','method'])[col].mean().groupby('method').mean().dropna().sort_values()
        if g.empty:return
        fig,ax=plt.subplots(figsize=(8,max(3,len(g)*.43)));ax.barh(g.index,g.values,color=cmap(np.linspace(.18,.85,len(g))),alpha=.85);ax.set_xlabel(col.replace('_',' '));ax.set_title(title);ax.grid(axis='x',alpha=.15);save(fig,name)
    main=run[run.stage=='V31'];bar(main,'spearman','01_main_spearman','Ranking agreement');bar(main,'jaccard_frac_0.2','02_main_jaccard','Top-20% agreement');bar(main,'score_mae','03_score_mae','Laplacian score error')
    rr=run[run.stage=='V32'];
    if not rr.empty and 'delta_spearman' in rr:
        z=rr[rr.method=='v3_adaptive'].copy();z['method']=z['policy'].fillna('sensitivity')+' / gated='+z['gated'].map(lambda x:str(x) if pd.notna(x) else 'True');bar(z,'delta_spearman','04_refinement','Refinement: change in ranking agreement');bar(z,'audit_proxy_final','05_audit_proxy','Independent audit proxy after refinement')
    cert=run[run.stage=='V33'];
    if not cert.empty and 'cert_top_0.2' in cert:
        g=cert.dropna(subset=['cert_top_0.2']).copy();g['rate']=g['cert_top_0.2'].astype(float);fig,ax=plt.subplots(figsize=(7,4));
        for i,(m,z) in enumerate(g.groupby('method')):
            u=z.groupby('cert_fraction').rate.mean();ax.plot(u.index,u.values,'o-',label=m,color=cmap(.15+.65*i/max(1,g.method.nunique()-1)))
        ax.set(xlabel='Requested exact pair fraction',ylabel='Top-20% certified fraction',ylim=(-.02,1.02),title='Certificate yield');ax.legend(fontsize=10);save(fig,'06_certificate_yield')
    sc=run[run.stage=='V37'];
    for ds,z in sc.groupby('dataset'):
        for field in ['runtime_method','stored_graph_bytes','peak_rss_bytes','peak_vram_bytes']:
            if field not in z:continue
            fig,ax=plt.subplots(figsize=(7.5,4.7));used=False
            for i,(m,g) in enumerate(z.groupby('method')):
                u=g.groupby('n_actual')[field].median().dropna();u=u[u>0]
                if not len(u):continue
                used=True;ax.plot(u.index,u.values/(1048576 if 'bytes' in field else 1),'o-',label=m,color=cmap(.12+.78*i/max(1,z.method.nunique()-1)))
            if used:ax.set(xscale='log',yscale='log',xlabel='Observations',ylabel=field.replace('_',' ')+(' (MiB)' if 'bytes' in field else ' (s)'),title=f'Scaling — {ds}');ax.legend(fontsize=9);ax.grid(alpha=.15);save(fig,f'07_{ds}_{field}')
            else:plt.close(fig)
    if not down.empty:
        for classifier,z in down[down.stage=='V35'].groupby('classifier'):
            col='nmi' if classifier=='kmeans' else 'macro_f1'
            if col not in z:continue
            f=z[np.isclose(z.fraction,.25)];bar(f,col,f'08_{classifier}_25pct',f'{classifier}: 25% features')
    bb=run[run.stage=='V38'];
    if not bb.empty and 'spearman' in bb:
        z=bb.dropna(subset=['spearman','stored_graph_bytes']);fig,ax=plt.subplots(figsize=(7.5,4.7));
        for i,(m,g) in enumerate(z.groupby('method')):ax.scatter(g.stored_graph_bytes/1048576,g.spearman,label=m,color=cmap(.15+.7*i/max(1,z.method.nunique()-1)),alpha=.65)
        ax.set(xscale='log',xlabel='Actual stored graph (MiB)',ylabel='Spearman',title='Quality–storage trade-off: reference-eligible runs');ax.legend();save(fig,'09_budget_tradeoff')
    rob=run[run.stage=='V36'];
    if not rob.empty and 'geometry' in rob and 'spearman' in rob:
        for geom,z in rob.dropna(subset=['geometry','severity','spearman']).groupby('geometry'):
            fig,ax=plt.subplots(figsize=(7,4));
            for i,(m,g) in enumerate(z.groupby('method')):
                a=g.groupby('severity').spearman.mean();ax.plot(a.index,a.values,'o-',label=m,color=cmap(.15+.7*i/max(1,z.method.nunique()-1)))
            ax.set(xlabel='Severity',ylabel='Spearman',title=f'Robustness — {geom}',ylim=(-1.05,1.05));ax.legend(fontsize=9);save(fig,f'10_{geom}')

def reproducibility(profile):
    import importlib.metadata as md
    mods={}
    for name in ['numpy','scipy','scikit-learn','pandas','joblib','psutil','matplotlib','torch']:
        try:mods[name]=md.version(name)
        except md.PackageNotFoundError:mods[name]=None
    gpu=[]
    try:
        import torch
        if torch.cuda.is_available():gpu=[dict(name=torch.cuda.get_device_name(i),memory=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())]
    except ImportError:pass
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')};atomic(REPORT/f'environment_{profile}.json',dict(version=VERSION,python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),ram=psutil.virtual_memory().total,gpus=gpu,packages=mods,script_sha256=files,threads={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},exact_convention='dense RBF including diagonal W_ii=1; common seed-derived median-distance kernel; no rank/selection cache; exact reference cache excluded from method time',certificate='analytic triangle inequality bounds in real arithmetic; floating point guard is not directed-rounding interval arithmetic; exact-assisted tiers reported separately',timing='synchronized fresh method call including bandwidth, representatives, kernels, factorization, scores and refinement; preprocessing and CUDA initialization excluded; profiling stages sequential fresh workers',downstream='split before preprocessing and feature selection; labels not used by graph methods; feature fractions fixed; RCV1 existing chronological split',source='V2 readers and baseline core copied from saved original V2 source; V2 files unchanged'))
    m=ROOT/'reports/dataset_manifest.json'
    if m.exists():
        (REPORT/'dataset_manifest_snapshot.json').write_bytes(m.read_bytes());atomic(REPORT/'dataset_manifest_sha256.json',dict(sha256=hashlib.sha256(m.read_bytes()).hexdigest()))
    info=[]
    for ds in datasets():
        p=data.DATA/'openml'/ds/'metadata.json';meta=json.loads(p.read_text()) if p.exists() else {};info.append(dict(dataset=ds,url=f'https://www.openml.org/d/{ds}',metadata=json.dumps(meta,sort_keys=True),local_data_path=str(data.DATA/'openml'/ds/'data.arff')))
    pd.DataFrame(info).to_csv(REPORT/'dataset_metadata.csv',index=False)
    try:(REPORT/f'pip_freeze_{profile}.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True,timeout=60))
    except Exception:pass

def report(profile):
    f,d,h=collect(profile);folder=OUT/'STATS'/profile;fig=OUT/'FIGURES'/profile;folder.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    f.to_csv(folder/'runs.csv',index=False);d.to_csv(folder/'downstream.csv',index=False);h.to_csv(folder/'refinement_history.csv',index=False)
    if f.empty:return
    f.groupby(['stage','status'],dropna=False).size().rename('runs').reset_index().to_csv(folder/'status.csv',index=False);r=f[f.status=='done'].copy();main=r[r.stage=='V31'];metrics_list=['spearman','kendall','jaccard_frac_0.2','score_mae','relative_l2','runtime_method','stored_graph_bytes','peak_rss_bytes','peak_vram_bytes']
    if not main.empty:
        # Equal dataset weighting, separate repeated-seed variability.
        numeric=[x for x in metrics_list if x in main];by=main.groupby(['dataset','method'])[numeric].mean().reset_index();by.to_csv(folder/'main_dataset_means.csv',index=False);by.groupby('method')[numeric].agg(['mean','median','std','count']).to_csv(folder/'main_summary.csv')
    tests=[]
    for b in ['v3_nmf','v3_adaptive']:
        for metric in ['spearman','kendall','jaccard_frac_0.2','score_mae']:tests+=paired(main,metric,['dataset','seed'],b)
    pd.DataFrame(tests).to_csv(folder/'paired_main.csv',index=False)
    rr=r[(r.stage=='V32') & (r.method=='v3_adaptive')].copy();rp=[]
    if not rr.empty and 'delta_spearman' in rr:
        rr['method']=rr['policy'].fillna('sensitivity')+' / gated='+rr['gated'].map(lambda x:str(x) if pd.notna(x) else 'True')
        rp=paired(rr,'delta_spearman',['dataset','seed'],base='sensitivity / gated=True')
    pd.DataFrame(rp).to_csv(folder/'paired_refinement.csv',index=False)
    # Friedman restricted to complete paired dataset-level panels.
    fried=[]
    for metric in ['spearman','kendall','jaccard_frac_0.2']:
        if metric not in main:continue
        p=main.pivot_table(index=['dataset','seed'],columns='method',values=metric).dropna();p=p.groupby(level=0).mean()
        if len(p)>=3 and p.shape[1]>=3:
            try:t=friedmanchisquare(*[p[z].to_numpy() for z in p]);fried.append(dict(metric=metric,datasets=len(p),methods=p.shape[1],statistic=t.statistic,p=t.pvalue))
            except ValueError:pass
    pd.DataFrame(fried).to_csv(folder/'friedman.csv',index=False)
    dt=[]
    if not d.empty:
        for (stage,clf,frac),z in d.groupby(['stage','classifier','fraction']):
            unit=['dataset','seed']+(['imbalance'] if stage=='V36' and 'imbalance' in z else [])
            for metric in ['macro_f1','balanced_accuracy','minority_recall','nmi','ari','micro_f1','hamming_loss']:
                for line in paired(z,metric,unit):dt.append(line|dict(stage=stage,classifier=clf,fraction=frac))
        group_mean(d,['stage','classifier','fraction','method'],['macro_f1','accuracy','balanced_accuracy','minority_recall','nmi','ari','micro_f1','hamming_loss','cluster_accuracy']).to_csv(folder/'downstream_summary.csv',index=False)
    pd.DataFrame(dt).to_csv(folder/'paired_downstream.csv',index=False)
    for st,keys,ms in [('V32',['method','policy','gated'],['initial_spearman','spearman','delta_spearman','accepted_steps','accept_proxy_initial','accept_proxy_final','audit_proxy_initial','audit_proxy_final','nnz']),('V33',['method','cert_fraction'],['cert_coverage','cert_top_0.1','cert_top_0.2','cert_top_0.5','cert_violation_0.2','cert_finite_fraction','cert_mean_width','cert_exact_fraction','cert_runtime']),('V34',['method'],['exact_reference_max_abs','spearman','score_mae']),('V36',['dataset','method','geometry','severity','d','noise','noise_level','imbalance'],metrics_list+['clean_spearman']),('V37',['dataset','n_actual','device','method'],metrics_list+['baseline_rss_bytes','peak_rss_increment_bytes','peak_reserved_vram_bytes','candidate_buffer_bytes']),('V38',['dataset','n_actual','method','budget_per_row'],metrics_list+['within_budget']),('V39',['dataset','method','target_bandwidth'],metrics_list)]:
        g=r[r.stage==st].copy()
        for col in ms:
            if col in g and (col.startswith('cert_top') or col.startswith('cert_violation') or col=='within_budget'):g[col]=pd.to_numeric(g[col],errors='coerce')
        group_mean(g,keys,ms).to_csv(folder/f'{st}_summary.csv',index=False)
    scale=r[r.stage=='V37']; spairs=[]
    for metric in ['runtime_method','stored_graph_bytes','peak_rss_bytes','peak_vram_bytes']:
        if metric not in scale:continue
        for (ds,size,dev),z in scale.groupby(['dataset','n_actual','device']):
            for b in ['v3_nmf','v3_adaptive']:
                for comp in ['exact_block','exact_dense','nystrom','v2_nonnegative','v2_anchor']:
                    p=z[z.method==b].groupby('seed')[metric].mean();q=z[z.method==comp].groupby('seed')[metric].mean();joined=pd.concat([p,q],axis=1,keys=['v3','baseline']).dropna();joined=joined[(joined.v3>0)&(joined.baseline>0)]
                    if len(joined):spairs.append(dict(dataset=ds,n_actual=size,device=dev,metric=metric,method=b,baseline=comp,matched_seeds=len(joined),median_baseline_over_v3=float(np.median(joined.baseline/joined.v3))))
    pd.DataFrame(spairs).to_csv(folder/'matched_scaling_ratios.csv',index=False)
    plots(fig,r,d);reproducibility(profile);log(f'STATS {folder} ({len(r)} completed)');log(f'FIGURES {fig}')
    if not main.empty:print(main.groupby('method')[[z for z in ['spearman','jaccard_frac_0.2','score_mae'] if z in main]].mean().sort_values('spearman',ascending=False).to_string())

def cli():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['init','run','freeze','status','retry','report']);p.add_argument('--profile',choices=['smoke','full'],default='full');p.add_argument('--phase',choices=['tune','confirm','scale','all'],default='all');p.add_argument('--workers',type=int,default=4);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--stages');a=p.parse_args()
    if a.command=='init':
        if a.profile=='smoke':initialize('smoke','all')
        elif a.phase=='tune':initialize('full','tune')
        else:
            chosen=json.loads((REPORT/'frozen_config.json').read_text());initialize('full','confirm',chosen)
    elif a.command=='freeze':freeze()
    elif a.command=='run':run(a.profile,a.phase,max(1,a.workers),a.device,a.stages)
    elif a.command=='status':status(a.profile)
    elif a.command=='report':report(a.profile)
    elif a.command=='retry':
        with (OUT/'runner.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);db=conn();db.execute("update jobs set state='pending',error=null where profile=? and state='failed'",(a.profile,));db.commit();status(a.profile)
if __name__=='__main__':cli()
CLFS_V3_EMBED_3_END
if [[ -f "$SRC/clfs_v3.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/clfs_v3.py"; then echo "[ERROR] Existing V3 release source differs: $SRC/clfs_v3.py" >&2; rm -f "$TMP"; exit 3; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/clfs_v3.py"; fi
TMP="$SRC/.selftest_v3.py.install.$$"
cat > "$TMP" <<'CLFS_V3_EMBED_4_END'
"""Reproducible mathematical and implementation tests (not evidence of benchmark superiority)."""
import numpy as np
import scipy.sparse as sp
from core_v3 import exact,nmf_symmetric,positive_assignment,factor,interval_certificate,run_rank,metrics,sigma2
from sklearn.datasets import make_blobs
from clfs_v3 import BASE

def test(device):
    rng=np.random.default_rng(42);X=rng.normal(size=(90,8));X[:,0]=X[:,1]*.5+rng.normal(scale=.02,size=90);s2=sigma2(X,42)
    for x,dev in [(X,device),(sp.csr_matrix(X),'cpu')]:
        a=exact(x,s2,dev,True);b=exact(x,s2,dev,False)
        np.testing.assert_allclose(a['scores'],b['scores'],rtol=1e-9,atol=1e-10)
        D=((X[:,None]-X[None,:])**2).sum(2);W=np.exp(-D/s2);deg=W.sum(1);mu=deg@X/deg.sum();Q=X-mu;expected=(.5*(W[:,:,None]*(X[:,None,:]-X[None,:,:])**2).sum((0,1)))/(deg@(Q*Q));np.testing.assert_allclose(a['scores'],expected,rtol=1e-9,atol=1e-10)
        anchors=X[:12];B=np.exp(-((anchors[:,None]-anchors[None,:])**2).sum(2)/s2);P,h=nmf_symmetric(B,4,42);assert np.all(P>0) and np.all(np.diff(h)<=1e-11)
        dd=((X[:,None]-anchors[None,:])**2).sum(2);ids=np.argsort(dd,axis=1)[:,:5];ds=np.take_along_axis(dd,ids,1)
        for mode in ('softmax','kernel_nnls'):
            Z=positive_assignment(ids,ds,np.full(len(X),4),12,s2,.15,B,mode);assert np.all(Z.data>0); H=Z@P; W2=H@H.T;d2=W2.sum(1);assert np.all(d2>0);m=factor(x,Z,P,None,dev);m2=d2@X/d2.sum();Q=X-m2;target=.5*(W2[:,:,None]*(X[:,None,:]-X[None,:,:])**2).sum((0,1))/(d2@(Q*Q));np.testing.assert_allclose(m['scores'],target,rtol=1e-8,atol=1e-10)
        for frac in [0,.15,1.]:
            c=BASE|dict(seed=42,cert_m=8,bins=1,cert_fraction=frac,cert_exact_all=frac==1.);res=interval_certificate(x,a['scores'],s2,c,dev,a['scores']);assert res['cert_coverage']==1.0;assert not res['cert_violation_0.2'];assert np.all(res['interval_lower']<=a['scores']+1e-8);assert np.all(res['interval_upper']>=a['scores']-1e-8)
            if frac==1.:assert res['cert_pairs_evaluated']==len(X)**2
    Y=rng.normal(size=(600,6));sy=sigma2(Y,42);np.testing.assert_allclose(exact(Y,sy,device,True)['scores'],exact(Y,sy,device,False)['scores'],rtol=1e-9,atol=1e-10)
    c=BASE|dict(method='v3_adaptive',seed=49,m=16,q=6,k0=3,kmax=8,probes=1024,steps=2);r=run_rank(X,c,device);assert np.all(r['degree']>0);assert np.all(np.isfinite(r['scores']));assert all(not h['accepted'] or h['proxy_candidate']<h['proxy_before'] for h in r['history']);print(f'PASS {device}: exact/dense/sparse, explicit quadratic forms, NMF, NNLS, interval containment and adaptive gate')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args();test('cpu')
    if a.device!='cpu':
        try:import torch
        except ImportError:torch=None
        if torch is not None and torch.cuda.is_available():test('cuda')
        elif a.device=='cuda':raise RuntimeError('CUDA requested but unavailable')
CLFS_V3_EMBED_4_END
if [[ -f "$SRC/selftest_v3.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/selftest_v3.py"; then echo "[ERROR] Existing V3 release source differs: $SRC/selftest_v3.py" >&2; rm -f "$TMP"; exit 3; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/selftest_v3.py"; fi
TMP="$SRC/.README.md.install.$$"
cat > "$TMP" <<'CLFS_V3_EMBED_5_END'
# CLFS V3 — targeted revision experiments (3.0.0)

## Run on the existing server

Save `CLFS_V3_ALL.sh` to `/home/tahiti/CLFS_Revision` and execute:

```bash
cd /home/tahiti/CLFS_Revision
bash CLFS_V3_ALL.sh all 4 auto
```

The self-contained script installs only a versioned V3 source directory, reuses `/home/tahiti/Malashin_Projects/.venv_a100/bin/python` and the existing `datasets/` and read-only `V2/raw_cache/`. It does not install dependencies, download data, write to V2 or delete any completed result. Override `CLFS_ROOT`, `CLFS_PYTHON` and `CLFS_THREADS` if required. `all` conducts smoke, tuning, freezes one validation-selected configuration, confirmation, then sequential profiling and reporting. `resume` continues without rerunning successful trials. `retry` resets failed trials only; skipped trials reflect predeclared limits or unavailable data. `status` and `report` work during/after experiments. `plan` shows counts before execution. `tune`, `confirm`, `scale`, `smoke` run individual phases. Foreground execution; logs tee to `V3/logs/`. A full run can take many hours depending on hardware and sparse RCV1 cost. Use `cpu` to avoid contending with other GPU jobs.

## Experimental blocks

- TUNE: deterministic disjoint OpenML tuning/confirmation split (12/60 for 72 IDs), three new tuning seeds. NMF factor width/landmark budget, sparse assignment width/temperature, and nonnegative kernel projection versus softmax. Failed/undefined tuning results receive Jaccard=0 and Spearman=-1 for selection; ≥80% finite coverage required. Best Jaccard, then Spearman, then storage. Frozen JSON; never select from confirmation. This is not a genuinely new external benchmark: V2 already exposed these datasets.
- V31: ten methods on all confirmation datasets, five fresh seeds; same reference RBF, dataset-weighted ranking metrics. V2 baselines are frozen snapshots. NMF and its ablations use the chosen settings. Nyström and V2 retain their V2 defaults; matched budget study separately controls storage.
- V32: sensitivity/random/distance proposal policies with empirical gate, ungated sensitivity control, fixed NMF control. Initial/final ranking error, graph size, independent audit proxy, paired tests.
- V33: data-dependent analytic score intervals (zero exact pairs and bounded exact-assisted tiers); separate fully exact-assisted small diagnostic. Candidate top-k certification, coverage, violations, cost and fraction certified, even when zero.
- V34: dense and block exact code equivalence, including legacy V2 paths on identical samples, shared bandwidth and reference metric. Tiny differences in nearly tied feature ranks should be interpreted alongside absolute score error.
- V35: held-out kNN, logistic regression, random forest, k-means; feature fractions 10/25/50/75%, full-feature baseline; variance on unscaled training preprocessing; random baseline; chronological multi-label RCV1 OvR logistic. Train-only preprocessing and graph/feature ranking. Label-frequency-aware train/test split. Classes with <2 examples are not used in held-out evaluation. All-feature baseline uses 100% only. Paired dataset/seed tests on common successful runs.
- V36: synthetic geometry, noise, high dimensionality, class imbalance and downstream minority recall; perturbed-reference accuracy and clean-reference agreement where available.
- V37: sequential isolated-worker profiling across sizes including full real datasets; common caps for exact dense/block, actual sizes, wall time, stored graph, candidate buffers, peak RSS and CUDA allocated/reserved memory, matched successful seed ratios. No rank or landmark cache. Reference calculations happen after method timing. Exact reference caps are design limits, not out-of-memory measurements.
- V38: matching maximum retained graph-storage budget (64/128/256/512 bytes per row), actual storage, achieved factor widths, quality where full reference tractable. This is not an equal total system-memory benchmark.
- V39: common target bandwidth sensitivity; each bandwidth is evaluated against its own full Gaussian reference, not a changed target hidden inside an accuracy comparison.

## Numerical method

Reference affinity `W_ij = exp(-||x_i-x_j||²/s²)` including self-loops. Positive row-stochastic local assignments or nonnegative local kernel projection supported. The latter uses multiplicative updates for `min_{z>=0} z^T B_sub z - 2 k(x,A_sub)^T z + ridge ||z||²` over the nearest available anchors (20 iterations). Its kernel-based weights can have sum less than one for poorly represented points. Positive low-rank core `P P^T` is obtained by safeguarded symmetric NMF of the Gaussian landmark kernel: damped multiplicative steps retain only non-increasing Frobenius reconstruction error. Strictly positive numerical floors prevent empty rows and degree zeros; the graph `Z P P^T Z^T` is entrywise positive and PSD in real arithmetic, with rank at most the factor width. `v3_full` uses the full nonnegative representative kernel, `v3_clipped` clips a truncated spectral core (not assumed rank q or PSD), and `v3_rbf_factor` uses positive columns without fitting. No claim is made that NMF yields the globally optimal factorization or that any V3 variant outperforms V2 before confirmation runs.

Refinement selects rows using feature-weighted random-pair residuals or control policies. Gate combines normalized weighted affinity error and pair-estimated score distortion at the ranking boundary; accepts only a positive empirical improvement exceeding tolerance and one paired loss standard error, unless explicitly ungated. Proposal, acceptance and audit pairs use separate deterministic random streams. Acceptance pairs can be reused across steps; the gate **is not a statistical-confidence or deterministic guarantee on the full ranking**. Audit pairs are not used for acceptance. Actual score changes are evaluated against exact scores for reference-eligible data only.

## What the certificate means

For each cell C_a around representative a with radius r_a, triangle inequality gives lower/upper reference Gaussian affinities from distance between representative centers ± radii; for every i in C_a, j in C_b:

`L_ab <= W_ij <= U_ab`.

Therefore `d_i^- = Σ_j L_g(i),g(j) <= d_i <= d_i^+` and the Laplacian energy `E_W(f)=0.5 Σ_ij W_ij(f_i-f_j)^2` lies between the analogous lower and upper energies. The degree-centered variance is `V_D(f)=min_c Σ_i d_i(f_i-c)^2`; monotonicity of the weighted objective under nonnegative degree bounds gives `V_D^-(f) <= V_D(f) <= V_D^+(f)`. A score interval is `[E^-/V^+, E^+/V^-]`, with infinite upper bound if `V^-` is not positive enough. The selected set of k finite-scored features is certified only if its maximum upper bound is strictly lower than the minimum lower bound of every unselected nonconstant feature and the ranking domains agree. Otherwise abstain. Group sufficient statistics avoid a dense affinity matrix; optional exact cell-pair computation tightens both degree and energy bounds with recorded ordered pair work. Fully exact-assisted diagnostics are **not scalable certificates**. Limits cap exact pair work and feature arithmetic. Reference-assisted coverage is never used to generate the certificate. Floating point implementation uses numerical guards but does not implement formally verified directed-rounding interval arithmetic; claims should be conditional on mathematical bounds and numerical validity. Nonzero yield is not promised.

## Outputs and reproducibility

`V3/results/` per-trial JSON, `V3/arrays/` compressed scores and intervals, `V3/reference_cache/` exact scores (never used as candidate input, never in runtime), `V3/queue.sqlite` persistent status, `V3/reports/plan_*.json`, `frozen_config.json`, data split and package/hardware/source metadata. `V3/STATS/full` includes runs, downstream, individual refinement history, dataset-level summaries, paired bootstrap/Wilcoxon Holm, Friedman, runtime/memory ratios, certificate yield and sensitivity. Plots in `V3/FIGURES/full` use cream backgrounds and viridis. Report smoke and full independently. All reported errors/skips remain in the status table. Undefined scores are never imputed as successful outcomes. Missing matches excluded from paired inferential comparisons and match counts reported. On held-out confirmation means, all methods' available results are descriptive; paired statistics use common successful seeds. Statistical results should still be interpreted with the prior V2 exposure in mind.

CPU self-test exercises multiple exact blocks, sparse matrices, explicit pair-energy formula, positive factors, NNLS, interval coverage and gate acceptance. The local smoke queue exercises all main method paths, exact legacy comparison, perturbation, sparse, downstream, budgets and reporting; synthetic smoke outcomes are not claims of benchmark quality. CUDA and actual full datasets require the user's server; no simulated full results are included. Hardware timing uses synchronized method calls and isolated profiling workers, not cold process or preprocessing latency. Memory peaks are sampled process RSS and CUDA allocator stats, not total machine memory.
CLFS_V3_EMBED_5_END
if [[ -f "$SRC/README.md" ]]; then
  if ! cmp -s "$TMP" "$SRC/README.md"; then echo "[ERROR] Existing V3 release source differs: $SRC/README.md" >&2; rm -f "$TMP"; exit 3; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/README.md"; fi
# Source files are embedded above; the existing V2 directory is never used for writes.
export CLFS_ROOT="$ROOT" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CLFS_THREADS:-2}" MKL_NUM_THREADS="${CLFS_THREADS:-2}" OPENBLAS_NUM_THREADS="${CLFS_THREADS:-2}" NUMEXPR_NUM_THREADS="${CLFS_THREADS:-2}"
cd "$ROOT"; mkdir -p V3/logs
B="$SRC/clfs_v3.py"
if [[ ! -x "$PY" ]]; then echo "[ERROR] Existing Python not found: $PY. Set CLFS_PYTHON to the existing environment's executable." >&2; exit 2; fi
"$PY" - "$DEVICE" <<'PY'
import sys,numpy,scipy,sklearn,pandas,joblib,psutil,matplotlib
print(f'[ENV] Python {sys.version.split()[0]} | numpy {numpy.__version__} | sklearn {sklearn.__version__}')
if sys.argv[1]!='cpu':
    try:
        import torch
        print('[CUDA]',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')
        if sys.argv[1]=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA explicitly requested but unavailable')
    except ImportError:
        if sys.argv[1]=='cuda':raise SystemExit('CUDA explicitly requested but torch unavailable')
        print('[CUDA] no torch; auto uses CPU')
PY
invoke(){ "$PY" -u "$B" "$@"; }
smoke(){
  "$PY" -u "$SRC/selftest_v3.py" --device "$DEVICE" 2>&1 | tee V3/logs/selftest.log
  invoke init --profile smoke
  invoke run --profile smoke --workers 2 --device "$DEVICE" 2>&1 | tee -a V3/logs/smoke.log
  "$PY" - "$ROOT" <<'PY'
import sqlite3,sys
from pathlib import Path
D=sqlite3.connect(Path(sys.argv[1])/'V3/queue.sqlite');r=D.execute("select state,count(*) from jobs where profile='smoke' group by state").fetchall();print('[SMOKE]',r)
if not r or any(s!='done' for s,n in r):raise SystemExit('Smoke gate failed; full study not started. Inspect V3/logs/smoke.log; retry-smoke will requeue only failures.')
PY
  invoke report --profile smoke 2>&1 | tee -a V3/logs/smoke_report.log
}
tune(){
  invoke init --profile full --phase tune
  invoke run --profile full --phase tune --workers "$WORKERS" --device "$DEVICE" 2>&1 | tee -a V3/logs/tune.log
  invoke freeze --profile full
}
confirm(){
  invoke init --profile full --phase confirm
  invoke run --profile full --phase confirm --workers "$WORKERS" --device "$DEVICE" 2>&1 | tee -a V3/logs/confirm.log
  invoke report --profile full 2>&1 | tee -a V3/logs/report.log
}
scale(){
  invoke init --profile full --phase confirm
  invoke run --profile full --phase scale --workers 1 --device "$DEVICE" 2>&1 | tee -a V3/logs/scale.log
  invoke report --profile full 2>&1 | tee -a V3/logs/report.log
}
case "$MODE" in
  all) smoke; tune; confirm; scale ;;
  resume|run) tune; confirm; scale ;;
  smoke) smoke ;;
  retry-smoke) invoke retry --profile smoke; smoke ;;
  plan)
    invoke init --profile full --phase tune
    "$PY" - "$SRC" <<'PY'
import sys,collections
sys.path.insert(0,sys.argv[1]);import clfs_v3 as c
T=c.plan('full','tune'); H=c.plan('full','confirm',c.BASE); print('\n=== PLANNED FULL CONFIGURATIONS (confirmation will be frozen after tune) ===')
for k,v in sorted(collections.Counter(z['stage'] for z in T+H).items()):print(f'{k:8} {v:7}')
print('TOTAL',len(T)+len(H));print('TUNING / CONFIRM DATASETS:',*[len(x) for x in c.split()])
PY
    ;;
  tune) tune ;;
  confirm) confirm ;;
  scale) scale ;;
  status) invoke status --profile full ;;
  report|stats) invoke report --profile full ;;
  retry) invoke retry --profile full; tune; confirm; scale ;;
  *) echo "Usage: $0 all|resume|smoke|retry-smoke|plan|tune|confirm|scale|status|report|retry [workers] [auto|cpu|cuda]" >&2; exit 2 ;;
esac
