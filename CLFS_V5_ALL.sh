#!/usr/bin/env bash
set -euo pipefail
ROOT=${CLFS_ROOT:-/home/tahiti/CLFS_Revision}
PY=${CLFS_PYTHON:-/home/tahiti/Malashin_Projects/.venv_a100/bin/python}
MODE=${1:-all}; WORKERS=${2:-4}; DEVICE=${3:-auto}
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid worker count" >&2; exit 2; }
case "$DEVICE" in auto|cpu|cuda) ;; *) echo "Invalid device" >&2; exit 2 ;; esac
SRC="$ROOT/scripts/clfs_v5_release_427f5295ec77eefb"
mkdir -p "$SRC"
# All sources are embedded; V2, V3, V4 are not modified.
TMP="$SRC/.v2_core_snapshot.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_0_END'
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
CLFS_V5_EMBED_0_END
if [[ -f "$SRC/v2_core_snapshot.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/v2_core_snapshot.py"; then echo "[ERROR] Existing source differs: $SRC/v2_core_snapshot.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/v2_core_snapshot.py"; fi
TMP="$SRC/.data_v3.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_1_END'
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
DATA=ROOT/'datasets'; RAW=ROOT/'V5/raw_cache'; LEGACY_RAW=ROOT/'V2/raw_cache'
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
CLFS_V5_EMBED_1_END
if [[ -f "$SRC/data_v3.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/data_v3.py"; then echo "[ERROR] Existing source differs: $SRC/data_v3.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/data_v3.py"; fi
TMP="$SRC/.core_v3.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_2_END'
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
CLFS_V5_EMBED_2_END
if [[ -f "$SRC/core_v3.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/core_v3.py"; then echo "[ERROR] Existing source differs: $SRC/core_v3.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/core_v3.py"; fi
TMP="$SRC/.core_v4.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_3_END'
"""Score-aware positive graph factors. No full exact graph/labels used in optimization."""
import time, math
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from core_v3 import (run_rank as legacy_rank, factor, positive_assignment, nmf_symmetric,
    anchors,dist,knn,sigma2,nbytes,sets,metrics,squared_rows,dense,sync,exact)
EPS=1e-12

def selected_features(s,limit,seed):
    ix=sets(s,int(np.isfinite(s).sum())); k=len(ix)
    if k<=limit:return ix
    rng=np.random.default_rng(seed+991); part=[]
    for frac in (.1,.2,.5):
        c=int(k*frac); w=max(1,limit//10); part.extend(ix[max(0,c-w):c+w])
    part=np.unique(part); rest=np.setdiff1d(ix,part); extra=rng.choice(rest,min(len(rest),max(0,limit-len(part))),replace=False)
    return np.unique(np.r_[part,extra])[:limit]

def sample_target(x,features,s2,count,seed,f=None):
    """Independent uniform off-diagonal ordered pairs, exact diagonal moments included.
    Score is a ratio estimator, not a population-confidence guarantee."""
    n,d=x.shape; rng=np.random.default_rng(seed)
    if f is None:
        f=dense(x[:,features]).astype(float); f-=f.mean(0); f/=np.maximum(f.std(0),EPS)
    D=len(features); T=0.; M=np.zeros(D);Q=M.copy();E=M.copy(); block=max(1,min(2048,1_000_000//max(1,d)))
    for a in range(0,count,block):
        b=min(count,a+block);i=rng.integers(n,size=b-a);j=rng.integers(n-1,size=b-a);j+=j>=i
        W=np.exp(-squared_rows(x[i]-x[j])/s2); A=f[i]; B=f[j]
        T+=W.sum();M+=W@((A+B)*.5);Q+=W@((A*A+B*B)*.5);E+=W@((A-B)**2*.5)
    sc=n*(n-1)/count; T=n+sc*T; M=f.sum(0)+sc*M;Q=(f*f).sum(0)+sc*Q;E*=sc
    V=Q-M*M/max(T,EPS); out=E/np.maximum(V,EPS);return out,f

def features_stats(Z,f):
    return np.asarray(Z.sum(0)).ravel(),np.asarray(Z.T@f),np.asarray(Z.T@(f*f))

def score_and_gradient(P,stats,target=None):
    """Analytic gradient of mean squared score error; all moments use Z sufficient statistics."""
    u,A,B=stats; t=P.T@u;a=P.T@A;b=P.T@B; T=float(t@t); M=t@a;Q=t@b; H=(a*a).sum(0);V=Q-M*M/max(T,EPS); E=Q-H; valid=(V>EPS)&np.isfinite(V); s=np.full(len(V),np.nan);s[valid]=E[valid]/V[valid]
    if target is None:return s
    valid &= np.isfinite(target);idx=np.flatnonzero(valid)
    if not len(idx):return 1e4,np.zeros_like(P)
    A=A[:,idx];B=B[:,idx];a=a[:,idx];b=b[:,idx];M=M[idx];V=V[idx];s=s[idx];diff=s-target[idx];g=2*diff/(len(idx)*V)
    # dE - s*dV = (1-s)dQ - dH + 2s M/T dM - s(M/T)^2 dT
    wq=g*(1-s);wm=g*2*s*M/T;wt=-g*s*(M/T)**2
    G=np.outer(B@wq,t)+np.outer(u,b@wq)-2*(A*g)@a.T+np.outer(A@wm,t)+np.outer(u,a@wm)+2*wt.sum()*np.outer(u,t)
    return float(np.mean(diff*diff)),G

def optimize(P0,B,stats,train,validation,audit,c):
    """Nonnegative, fixed-rank factor optimization; independent model-selection proxy and audit."""
    scale=max(EPS,float((B*B).sum()));norm=max(EPS,float((P0*P0).sum())); shape=P0.shape; lam=float(c.get('kernel_reg',.025)); ridge=float(c.get('factor_reg',.005));history=[]
    def loss(p):
        P=p.reshape(shape); s,g=score_and_gradient(P,stats,train);R=P@P.T-B;D=P-P0
        return s+lam*float((R*R).sum())/scale+ridge*float((D*D).sum())/norm,(g+4*lam*(R@P)/scale+2*ridge*D/norm).ravel()
    def val(P,target):
        s=score_and_gradient(P,stats);v=np.isfinite(s)&np.isfinite(target);return float(np.mean((s[v]-target[v])**2)) if v.any() else math.inf
    v0=val(P0,validation); a0=val(P0,audit); candidates=[(v0,P0.copy())]
    def cb(p):
        P=p.reshape(shape); k=len(history)+1; v=val(P,validation);history.append(dict(step=k,training_objective=loss(p)[0],validation_loss=v));
        # Select among prespecified checkpoint iterates (including the final result).
        if k%4==0:candidates.append((v,P.copy()))
    res=minimize(loss,P0.ravel(),jac=True,method='L-BFGS-B',bounds=[(1e-12,None)]*P0.size,callback=cb,options=dict(maxiter=int(c.get('score_steps',16)),maxls=20,ftol=1e-10,maxcor=5))
    Pf=np.maximum(res.x.reshape(shape),1e-12);vf=val(Pf,validation);candidates.append((vf,Pf.copy())); best,P=min(candidates,key=lambda item:item[0]);gated=c['method']=='v4_score'; accepted=bool(best < v0-max(1e-8,1e-4*v0))
    if gated and not accepted:P=P0.copy()
    elif not gated:P=Pf
    v=val(P,validation);out=dict(score_accepted=bool(not np.array_equal(P,P0)),score_validation_initial=v0,score_validation_final=v,score_audit_initial=a0,score_audit_final=val(P,audit),score_train_initial=val(P0,train),score_train_final=val(P,train),score_optimizer_iterations=int(res.nit),score_optimizer_message=str(res.message),kernel_error_initial=float(np.linalg.norm(B-P0@P0.T)/math.sqrt(scale)),kernel_error_final=float(np.linalg.norm(B-P@P.T)/math.sqrt(scale)),score_gate_passed=accepted)
    return P,history,out

def run_rank(x,c,device):
    if c['method'] not in ('v4_score','v4_ungated'):return legacy_rank(x,c,device)
    n,d=x.shape;m=min(n,int(c['m']));q=min(m,int(c['q']));k=min(m,int(c['k0'])); t=time.perf_counter();s2=sigma2(x,c['seed'])*float(c.get('target_bandwidth',1.))**2
    A=anchors(x,m,c.get('strategy','minibatch'),c['seed']);ids,ds=knn(x,A,k,device);B=np.exp(-dist(A,A,device)/s2);B=(B+B.T)/2;np.fill_diagonal(B,1.);P0,h=nmf_symmetric(B,q,c['seed'],int(c.get('nmf_steps',50)));Z=positive_assignment(ids,ds,np.full(n,k),m,s2,c.get('temp',.15),B,c.get('assignment','kernel_nnls'));r=factor(x,Z,P0,device=device);initial=r['scores'].copy();timing=dict(initial_graph_and_scores=time.perf_counter()-t);t=time.perf_counter();F=selected_features(initial,int(c.get('score_features',48)),c['seed']);stats={};history=[];P=P0
    if len(F)>=2:
        count=int(c.get('score_pairs',24000));train,f=sample_target(x,F,s2,count,c['seed']+319001);validation,_=sample_target(x,F,s2,count,c['seed']+319002,f);audit,_=sample_target(x,F,s2,count,c['seed']+319003,f);P,history,stats=optimize(P0,B,features_stats(Z,f),train,validation,audit,c)
        if stats['score_accepted']:r=factor(x,Z,P,device=device)
    timing['score_optimization']=time.perf_counter()-t;bytes_=nbytes(Z)+P.nbytes;r.update(stats,initial_scores=initial,history=history,bandwidth=s2,graph_bytes=bytes_,stored_graph_bytes=bytes_,candidate_buffer_bytes=ids.nbytes+ds.nbytes,nnz=int(Z.nnz),effective_landmarks=m,rank_effective=q,min_factor=float(P.min()),factor_type='nonnegative_low_rank_score_aware',timing=timing,n_score_features=len(F),score_probe_draws=3*int(c.get('score_pairs',24000)) if len(F)>=2 else 0)
    if c.get('cert_mode')=='probabilistic_cv':r['_cert_Z']=Z;r['_cert_P']=P
    return r
CLFS_V5_EMBED_3_END
if [[ -f "$SRC/core_v4.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/core_v4.py"; then echo "[ERROR] Existing source differs: $SRC/core_v4.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/core_v4.py"; fi
TMP="$SRC/.cert_v4.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_4_END'
"""Deterministic real-arithmetic hierarchical bounds + separate finite-sample confidence bounds.
All interval arithmetic here is float64 with guards, not directed-rounded verified arithmetic.
"""
import time,heapq,math
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from core_v3 import dense,sets,squared_rows
EPS=1e-12

def normalized(x):
    X=dense(x).astype(float,copy=True);lo=X.min(0);span=X.max(0)-lo;valid=span>0;Y=(X-lo)/np.where(valid,span,1);return X,Y,valid

def bounds_from_moments(L,U):
    # For graph lower/upper affinity matrices, degree-centered variance is monotone.
    vL=L[2]-L[1]**2/np.maximum(L[0],EPS);vU=U[2]-U[1]**2/np.maximum(U[0],EPS)
    slack=1e-9*np.maximum(1,U[0]); low=np.maximum(L[3]-slack,0)/np.maximum(vU+slack,EPS);high=np.full_like(low,2.);good=vL>slack;high[good]=np.minimum(2.,(U[3,good]+slack[good])/(vL[good]-slack[good]));bad=(low>high)|~np.isfinite(low)|~np.isfinite(high);low[bad]=0;high[bad]=2;return low,high

def certificate_stats(lower,upper,valid,scores,ref=None):
    ix=np.flatnonzero(valid);l=lower[ix];u=upper[ix];count=len(ix);domain=bool(np.array_equal(valid,np.isfinite(scores)));out=dict(cert_applicable=domain,cert_valid_features=count,cert_mean_width=float(np.mean(u-l)) if count else None,cert_median_width=float(np.median(u-l)) if count else None,cert_finite_fraction=float(np.isfinite(u).mean()) if count else 0.)
    membership=[];exclude=[];discovered=[]
    for f in (.1,.2,.5):
        tag=str(f);k=max(1,int(count*f));member=np.zeros(len(valid),bool);excluded=member.copy();ident=member.copy();candidate=False;found=False;gap=None;igap=None
        if 0<k<count:
            # Number of other possible predecessors / definite predecessors (strict ties handled conservatively).
            possible=np.searchsorted(np.sort(l),u,side='right')-1; definite=np.searchsorted(np.sort(u),l,side='left')
            member[ix[possible<k]]=True;excluded[ix[definite>=k]]=True
            sel=ix[np.argsort(u,kind='stable')[:k]];other=np.setdiff1d(ix,sel);igap=float(lower[other].min()-upper[sel].max());found=igap>0
            if found:ident[sel]=True
            if domain:
                chosen=sets(scores,k);other=np.setdiff1d(ix,chosen);gap=float(lower[other].min()-upper[chosen].max());candidate=gap>0
            if f==.2:membership=member;exclude=excluded;discovered=ident
        out.update({f'cert_top_{tag}':bool(candidate),f'identified_top_{tag}':bool(found),f'cert_gap_{tag}':gap,f'identified_gap_{tag}':igap,f'membership_count_{tag}':int(member.sum()),f'exclusion_count_{tag}':int(excluded.sum()),f'decision_fraction_{tag}':float((member|excluded).sum()/max(1,count))})
        if ref is not None:
            match=bool(np.array_equal(np.isfinite(ref),valid));true=set(sets(ref,k));out[f'cert_violation_{tag}']=bool(candidate and (not match or set(sets(scores,k))!=true));out[f'identified_violation_{tag}']=bool(found and (not match or set(np.flatnonzero(ident))!=true));out[f'membership_violation_{tag}']=bool(match and (not set(np.flatnonzero(member)).issubset(true) or bool(set(np.flatnonzero(excluded))&true)))
    if ref is not None:
        sel=np.isfinite(ref)&valid;out['cert_reference_domain_match']=bool(np.array_equal(np.isfinite(ref),valid));out['cert_coverage']=float(np.mean((ref[sel]>=lower[sel]-1e-8)&(ref[sel]<=upper[sel]+1e-8))) if sel.any() else None;out['cert_all_covered']=bool(sel.any() and np.all((ref[sel]>=lower[sel]-1e-8)&(ref[sel]<=upper[sel]+1e-8)))
    out.update(membership_top20=np.asarray(membership,bool),exclusion_top20=np.asarray(exclude,bool),identified_set_top20=np.asarray(discovered,bool))
    return out

class Node:
    def __init__(self,X,Y,ix):
        self.ix=ix;self.n=len(ix);R=X[ix];Z=Y[ix];self.center=R.mean(0);self.radius=math.sqrt(float(np.max(np.sum((R-self.center)**2,axis=1))));self.lo=R.min(0);self.hi=R.max(0);self.s=Z.sum(0);self.q=(Z*Z).sum(0);self.children=None
    def split(self,X,Y,leaf):
        if self.n<=leaf:return None
        if self.children is None:
            j=int(np.argmax(self.hi-self.lo));ix=self.ix[np.argsort(X[self.ix,j],kind='stable')];a=len(ix)//2;self.children=(Node(X,Y,ix[:a]),Node(X,Y,ix[a:]))
        return self.children

def block_base(a,b):
    # All quantities are sums of ordered-edge degree moments and half ordered-edge energy.
    if a is b:
        T=a.n*(a.n-1);M=(a.n-1)*a.s;Q=(a.n-1)*a.q;E=a.n*a.q-a.s*a.s
    else:
        T=2*a.n*b.n;M=b.n*a.s+a.n*b.s;Q=b.n*a.q+a.n*b.q;E=Q-2*a.s*b.s
    return np.vstack([np.full_like(M,T,dtype=float),M,Q,np.maximum(E,0)])

def affinity_interval(a,b,s2,parent=(0.,1.)):
    r=float(np.linalg.norm(a.center-b.center));pad=a.radius+b.radius;gap=np.maximum(0,np.maximum(a.lo-b.hi,b.lo-a.hi));span=np.maximum(abs(a.lo-b.hi),abs(a.hi-b.lo));dlo=max(max(0,r-pad),float(np.linalg.norm(gap)));dhi=min(r+pad,float(np.linalg.norm(span)));slack=1e-8*(1+r+pad+float(np.linalg.norm(span)));l=max(parent[0],max(0.,math.exp(-((dhi+slack)**2)/s2)-1e-13));u=min(parent[1],min(1.,math.exp(-(max(0,dlo-slack)**2)/s2)+1e-13));return (l,u) if l<=u else parent

def exact_block(X,Y,a,b,s2):
    W=np.exp(-cdist(X[a.ix],X[b.ix],'sqeuclidean')/s2);Z=Y[a.ix];V=Y[b.ix];
    if a is b:np.fill_diagonal(W,0.)
    rs=W.sum(1);cs=W.sum(0); T=float(rs.sum());M=rs@Z;Q=rs@(Z*Z);E=.5*(Q+cs@(V*V)-2*np.sum(Z*(W@V),axis=0))
    if a is not b:T*=2;M+=cs@V;Q+=cs@(V*V);E*=2
    return np.vstack([np.full(Y.shape[1],T),M,Q,np.maximum(E,0)])

def priority(base,l,u,boundary,variance,policy):
    if policy=='geometric':return float((u-l)*base[0,0])
    if len(boundary)==0:return float((u-l)*base[0,0])
    return float((u-l)*np.mean((base[3,boundary]+.25*base[2,boundary])/variance[boundary]))

def hierarchical(x,scores,s2,c):
    """Partition all unordered off-diagonal pairs into disjoint tree blocks; exact diagonal.
    First split by uncertainty, then evaluate highest-priority terminal blocks within cumulative caps.
    Exact reference never enters this function. Returns histories and per-checkpoint interval arrays.
    """
    start=time.perf_counter();X,Y,valid=normalized(x);n,d=X.shape;N=n*(n-1);root=Node(X,Y,np.arange(n));leaf=int(c.get('cert_leaf',12));maxblocks=min(int(c.get('cert_blocks',4096)),max(128,8_000_000//max(1,d)));policy=c.get('cert_policy','boundary');rows=[];arrays=[];f=sets(scores,int(np.isfinite(scores).sum()));k=max(1,len(f)//5);boundary=f[max(0,k-8):k+8];var=np.maximum(Y.var(0)*n,1e-10)
    diagonal=np.vstack([np.full(d,n,dtype=float),Y.sum(0),(Y*Y).sum(0),np.zeros(d)]);L=diagonal.copy();U=diagonal.copy();heap=[];terminal=[];serial=0;blocks=0;split_count=0
    def add(a,b,parent=(0.,1.)):
        nonlocal serial,blocks
        B=block_base(a,b)
        if B[0,0]==0:return
        l,u=affinity_interval(a,b,s2,parent);L[:]+=l*B;U[:]+=u*B;serial+=1;blocks+=1;heapq.heappush(heap,(-priority(B,l,u,boundary,var,policy),serial,a,b,l,u))
    add(root,root)
    while heap and blocks<maxblocks-2:
        entry=heapq.heappop(heap);_,_,a,b,l,u=entry
        if a is b:
            children=a.split(X,Y,leaf)
            if children is None:terminal.append(entry);continue
            v,w=children;parts=[(v,v),(v,w),(w,w)]
        else:
            # Split the wider cell if possible; otherwise split its partner.
            if a.radius>=b.radius:
                aa,bb=a,b
            else:aa,bb=b,a
            children=aa.split(X,Y,leaf)
            if children is None:aa,bb=bb,aa;children=aa.split(X,Y,leaf)
            if children is None:terminal.append(entry);continue
            parts=[(v,bb) for v in children]
        base=block_base(a,b);L-=l*base;U-=u*base;blocks-=1;split_count+=1
        for i,j in parts:add(i,j,(l,u))
    terminal.extend(heap);terminal.sort(key=lambda t:(t[0],t[1]));used=0;exact_calls=0;remaining=terminal;fractions=c.get('cert_grid',[0.,.02,.1,.2]);cap=int(c.get('cert_pair_cap',2_000_000));cap=min(cap,max(1,150_000_000//max(1,d)))
    for fraction in fractions:
        budget=min(int(float(fraction)*N),cap);next_=[]
        for entry in remaining:
            _,_,a,b,l,u=entry;cost=a.n*(a.n-1) if a is b else 2*a.n*b.n
            if used+cost>budget or a.n*b.n>500_000:next_.append(entry);continue
            B=block_base(a,b);E=exact_block(X,Y,a,b,s2);L+=E-l*B;U+=E-u*B;used+=cost;exact_calls+=1
        remaining=next_;lo,hi=bounds_from_moments(L,U);lo[~valid]=np.nan;hi[~valid]=np.nan;rows.append(dict(cert_kind='hierarchical',cert_policy=policy,cert_fraction=float(fraction),cert_pair_budget=budget,cert_pairs_evaluated=used,cert_exact_fraction=used/max(1,N),cert_blocks=blocks,cert_splits=split_count,cert_exact_blocks=exact_calls,cert_runtime=time.perf_counter()-start,cert_numeric_only=True));arrays.append((lo.copy(),hi.copy()))
    return rows,arrays,valid

def probabilistic(x,scores,s2,c):
    """Independent uniform off-diagonal ordered pairs with replacement; simultaneous empirical
    Bernstein bounds over features, moments, both sides and predetermined checkpoints.
    Uses exact diagonal; no data-dependent sampling or reference. Confidence, not deterministic proof.
    """
    start=time.perf_counter();X,Y,valid=normalized(x);n,d=X.shape;N=n*(n-1);rng=np.random.default_rng(c['seed']+739101);grid=c.get('prob_grid',[.002,.01,.05,.2]);counts=[max(2,min(int(N*f),int(c.get('prob_pair_cap',200000)))) for f in grid];alpha=float(c.get('confidence_alpha',.05));log=math.log(4*(4*d)*len(counts)/alpha);s=np.zeros((4,d));ss=s.copy();used=0;rows=[];arrays=[];block=max(1,min(2048,500_000//max(1,d)));seen=set();diag=np.vstack([np.full(d,n,dtype=float),Y.sum(0),(Y*Y).sum(0),np.zeros(d)])
    for fraction,cap in zip(grid,counts):
        while used<cap:
            b=min(block,cap-used);i=rng.integers(n,size=b);j=rng.integers(n-1,size=b);j+=j>=i;w=np.exp(-squared_rows(X[i]-X[j])/s2);A=Y[i];B=Y[j];v=(np.broadcast_to(w[:,None],A.shape),w[:,None]*(A+B)*.5,w[:,None]*(A*A+B*B)*.5,w[:,None]*(A-B)**2*.5)
            for k,Z in enumerate(v):s[k]+=Z.sum(0);ss[k]+=(Z*Z).sum(0)
            seen.update((i.astype(np.int64)*n+j).tolist());used+=b
        mu=s/used;var=np.maximum((ss-s*s/used)/(used-1),0.);ran=np.array([1.,1.,1.,.5])[:,None];rad=np.sqrt(2*var*log/used)+7*ran*log/(3*(used-1));L=diag+N*np.maximum(mu-rad,0.);U=diag+N*np.minimum(mu+rad,ran);slack=1e-9*np.maximum(1,U[0]);vL=np.maximum(0,L[2]-U[1]**2/np.maximum(L[0],EPS));vU=np.maximum(0,U[2]-L[1]**2/np.maximum(U[0],EPS));lo=np.maximum(0,L[3]-slack)/np.maximum(vU+slack,EPS);hi=np.full(d,2.);good=vL>slack;hi[good]=np.minimum(2.,(U[3,good]+slack[good])/(vL[good]-slack[good]));bad=(lo>hi)|~np.isfinite(lo)|~np.isfinite(hi);lo[bad]=0;hi[bad]=2;lo[~valid]=np.nan;hi[~valid]=np.nan;rows.append(dict(cert_kind='probabilistic',cert_policy='uniform_iid',cert_fraction=float(fraction),cert_pair_budget=cap,cert_pairs_evaluated=used,cert_exact_fraction=used/max(1,N),cert_unique_ordered_pairs=len(seen),cert_unique_fraction=len(seen)/max(1,N),cert_runtime=time.perf_counter()-start,confidence_level=1-alpha,cert_numeric_only=True));arrays.append((lo.copy(),hi.copy()))
    return rows,arrays,valid

def probabilistic_cv(x,scores,s2,c,Z,P):
    """Independent residual sampling around a known positive low-rank control variate.
    Exact surrogate moments plus exact diagonal correction; confidence bounds on residual only.
    Conditional on the fixed candidate graph. RBF true weights and rescaled surrogate in [0,1].
    """
    start=time.perf_counter();X,Y,valid=normalized(x);n,d=X.shape;N=n*(n-1);H=np.asarray(Z@P);hn=np.einsum('ij,ij->i',H,H);H/=math.sqrt(max(1.,float(hn.max()))*(1+1e-12));hn=np.einsum('ij,ij->i',H,H);mass=H.sum(0);deg=H@mass;T=float(deg.sum());center=deg@Y/max(T,EPS);Y-=center;G=H.T@Y;M=deg@Y;Q=deg@(Y*Y);E=Q-(G*G).sum(0);dw=1-hn;base=np.vstack([np.full(d,T+dw.sum()),M+dw@Y,Q+dw@(Y*Y),E]);rng=np.random.default_rng(c['seed']+739103);grid=c.get('prob_grid',[.002,.01,.05,.2]);counts=[max(2,min(int(N*f),int(c.get('prob_pair_cap',200000)))) for f in grid];alpha=float(c.get('confidence_alpha',.05));log=math.log(4*(4*d)*len(counts)/alpha);s=np.zeros((4,d));ss=s.copy();rows=[];arrays=[];seen=set();used=0;block=max(1,min(2048,500_000//max(1,d)));R=np.array([1.,1.,1.,.5])[:,None]
    for fraction,cap in zip(grid,counts):
        while used<cap:
            b=min(block,cap-used);i=rng.integers(n,size=b);j=rng.integers(n-1,size=b);j+=j>=i;w=np.exp(-squared_rows(X[i]-X[j])/s2)-np.einsum('ij,ij->i',H[i],H[j]);A=Y[i];B=Y[j];v=(np.broadcast_to(w[:,None],A.shape),w[:,None]*(A+B)*.5,w[:,None]*(A*A+B*B)*.5,w[:,None]*(A-B)**2*.5)
            for k,V in enumerate(v):s[k]+=V.sum(0);ss[k]+=(V*V).sum(0)
            seen.update((i.astype(np.int64)*n+j).tolist());used+=b
        mu=s/used;var=np.maximum((ss-s*s/used)/(used-1),0.);rad=np.sqrt(2*var*log/used)+7*(2*R)*log/(3*(used-1));L=base+N*np.maximum(mu-rad,-R);U=base+N*np.minimum(mu+rad,R);L[0]=np.maximum(L[0],n);L[2:]=np.maximum(L[2:],0.);U[0]=np.minimum(U[0],n*n);mx=np.maximum(abs(L[1]),abs(U[1]));mn=np.where((L[1]<=0)&(U[1]>=0),0,np.minimum(abs(L[1]),abs(U[1])));slack=1e-9*np.maximum(1,U[0]);vL=np.maximum(0,L[2]-mx*mx/np.maximum(L[0],EPS));vU=np.maximum(0,U[2]-mn*mn/np.maximum(U[0],EPS));lo=np.maximum(0,L[3]-slack)/np.maximum(vU+slack,EPS);hi=np.full(d,2.);good=vL>slack;hi[good]=np.minimum(2.,(U[3,good]+slack[good])/(vL[good]-slack[good]));bad=(lo>hi)|~np.isfinite(lo)|~np.isfinite(hi)|np.any(L>U,axis=0);lo[bad]=0;hi[bad]=2;lo[~valid]=np.nan;hi[~valid]=np.nan;rows.append(dict(cert_kind='probabilistic_cv',cert_policy='low_rank_residual_iid',cert_fraction=float(fraction),cert_pair_budget=cap,cert_pairs_evaluated=used,cert_exact_fraction=used/max(1,N),cert_unique_ordered_pairs=len(seen),cert_unique_fraction=len(seen)/max(1,N),cert_runtime=time.perf_counter()-start,confidence_level=1-alpha,cv_residual_weight_std=float(np.sqrt(var[0,0])),cert_numeric_only=True));arrays.append((lo.copy(),hi.copy()))
    return rows,arrays,valid
CLFS_V5_EMBED_4_END
if [[ -f "$SRC/cert_v4.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/cert_v4.py"; then echo "[ERROR] Existing source differs: $SRC/cert_v4.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/cert_v4.py"; fi
TMP="$SRC/.core_v5.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_5_END'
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
CLFS_V5_EMBED_5_END
if [[ -f "$SRC/core_v5.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/core_v5.py"; then echo "[ERROR] Existing source differs: $SRC/core_v5.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/core_v5.py"; fi
TMP="$SRC/.gap_v5.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_6_END'
"""Simultaneous empirical-Bernstein comparison intervals with common low-rank control variate.
The certificate is probabilistic, conditional on the fixed candidate; floating-point guarded,
not directed-rounding validated numerics. Candidate pairs/checkpoints selected before draws.
"""
import math,time,heapq
import numpy as np
from core_v3 import squared_rows,sets
from cert_v4 import normalized
EPS=1e-15

def mul(a,b,c,d):
    v=np.stack([a*c,a*d,b*c,b*d]);return v.min(0),v.max(0)

def square(a,b):
    return np.where((a<=0)&(b>=0),0.,np.minimum(a*a,b*b)),np.maximum(a*a,b*b)

def quotient(a,b,c,d):
    return mul(a,b,1/np.maximum(d,EPS),1/np.maximum(c,EPS))

def moments_bounds(L,U,diag_var):
    tl=np.maximum(L[0],EPS);tu=np.maximum(U[0],tl);ml,mh=square(L[1],U[1]);sl,sh=quotient(ml,mh,tl,tu)
    vl=np.maximum(diag_var,L[2]-sh);vu=np.maximum(vl,U[2]-sl)
    el=np.maximum(0,L[3]);eu=np.maximum(el,U[3]);lo=np.clip(el/np.maximum(vu,EPS),0.,2.);hi=np.clip(eu/np.maximum(vl,EPS),0.,2.)
    bad=(lo>hi)|~np.isfinite(lo)|~np.isfinite(hi)|np.any(L>U,axis=0)|(vl<=EPS)
    lo[bad]=0.;hi[bad]=2.
    return lo,hi,vl,vu

def gap_bounds(L,U,pL,pU,a,b,t,lo,hi,vl,vu):
    """Bound S_b - S_a directly.
    For normalized features, V_f=Q_f-M_f^2/T.
    D=E_b-E_a-t*(Q_b-Q_a), C=(M_b^2-M_a^2)/T.
    S_b-S_a=[D+t*C+(t-S_a)*(Q_b-Q_a-C)]/V_b.
    Paired D, delta Q, delta M and sum M intervals share the same draws.
    """
    if not len(a):return np.empty(0),np.empty(0)
    cl,ch=mul(pL[2],pU[2],pL[3],pU[3]);cl,ch=quotient(cl,ch,L[0,a],U[0,a])
    dl,dh=pL[1]-ch,pU[1]-cl
    wl,wh=mul(t-hi[a],t-lo[a],dl,dh)
    numl=pL[0]+t*cl+wl;numh=pU[0]+t*ch+wh
    gl,gh=quotient(numl,numh,vl[b],vu[b])
    # Intersect with independent difference bounds; if a numerical inversion occurs abstain.
    gl=np.maximum(gl,lo[b]-hi[a]);gh=np.minimum(gh,hi[b]-lo[a])
    bad=(gl>gh)|~np.isfinite(gl)|~np.isfinite(gh)|(vl[b]<=EPS)|(L[0,a]<=EPS)|np.any(pL>pU,axis=0)|np.any(L[:,a]>U[:,a],axis=0)|np.any(L[:,b]>U[:,b],axis=0);gl[bad]=lo[b[bad]]-hi[a[bad]];gh[bad]=hi[b[bad]]-lo[a[bad]]
    return gl,gh

def chosen_pairs(scores,valid,cap):
    ix=np.flatnonzero(valid & np.isfinite(scores));ordered=ix[np.argsort(scores[ix],kind='stable')];k=max(1,int(len(ordered)*.2));sel=ordered[:k];out=ordered[k:]
    # Heap enumerates nearest boundary gaps, no quadratic candidate materialization.
    h=[(float(scores[out[0]]-scores[a]),int(a),0) for a in sel] if len(out) else []
    heapq.heapify(h);pairs=[]
    while h and len(pairs)<cap:
        _,a,j=heapq.heappop(h);pairs.append((a,int(out[j])))
        if j+1<len(out):heapq.heappush(h,(float(scores[out[j+1]]-scores[a]),a,j+1))
    arr=np.asarray(pairs,dtype=np.int64).reshape(-1,2);return sel,out,arr[:,0],arr[:,1]

def decisions(lo,hi,valid,scores,a,b,gl,gh):
    """Full-domain counts; untested cross-pairs must be proven via individual intervals."""
    ids=np.flatnonzero(valid);d=len(ids);k=max(1,int(d*.2));domain=np.array_equal(valid,np.isfinite(scores));me=np.zeros(len(valid),bool);ex=me.copy();ind_me=me.copy();ind_ex=me.copy();full=False;ind_full=False;new=0;rev=0
    if 0<k<d:
        before=np.zeros(len(valid),np.int64);after=before.copy()
        before[ids]=np.searchsorted(np.sort(hi[ids]),lo[ids],side='left')
        after[ids]=d-np.searchsorted(np.sort(lo[ids]),hi[ids],side='right')
        ind_me=valid&(after>=d-k);ind_ex=valid&(before>=k)
        pos=(gl>0)&(hi[a]>=lo[b]);neg=(gh<0)&(hi[b]>=lo[a])
        np.add.at(before,b[pos],1);np.add.at(after,a[pos],1);np.add.at(before,a[neg],1);np.add.at(after,b[neg],1)
        new=int(pos.sum());rev=int(neg.sum());me=valid&(after>=d-k);ex=valid&(before>=k)
        if domain:
            sel=sets(scores,k);other=np.setdiff1d(ids,sel);missing=int(np.sum(np.searchsorted(np.sort(lo[other]),hi[sel],side='right')))
            ind_full=missing==0;full=missing==new
    return dict(cert_applicable=bool(domain),cert_valid_features=d,cert_mean_width=float(np.mean(hi[ids]-lo[ids])) if d else None,
        independent_cert_top20=bool(ind_full),gap_cert_top20=bool(full),independent_identified_top20=bool(0<k<d and ind_me.sum()==k),gap_identified_top20=bool(0<k<d and me.sum()==k),
        independent_decision_fraction=float((ind_me|ind_ex).sum()/max(1,d)),gap_decision_fraction=float((me|ex).sum()/max(1,d)),
        gap_membership_count=int(me.sum()),gap_exclusion_count=int(ex.sum()),gap_new_forward_edges=new,gap_new_reverse_edges=rev,gap_tested_edges=len(a),gap_direct_positive=int((gl>0).sum()),gap_direct_negative=int((gh<0).sum())),me,ex,ind_me,ind_ex

def empirical(s,ss,N,ran,log):
    mu=s/N;var=np.maximum((ss-s*s/N)/(N-1),0.);rad=np.sqrt(2*var*log/N)+7*2*ran*log/(3*(N-1))+1e-12*np.maximum(1,ran)
    return np.maximum(mu-rad,-ran),np.minimum(mu+rad,ran)

def gap_certificate(x,scores,s2,c,Z,P,ref=None):
    start=time.perf_counter();X,Y,valid=normalized(x);n,d=X.shape;N=n*(n-1);scale0=N/(n*n)
    H=np.asarray(Z@P);hn=np.einsum('ij,ij->i',H,H);H/=math.sqrt(max(1.,float(hn.max()))*(1+1e-12));hn=np.einsum('ij,ij->i',H,H);degree=H@H.sum(0);T=degree.sum();center=degree@Y/max(T,EPS);Y-=center
    # Positive feature scaling improves comparability of residual differences, leaves Laplacian Score unchanged.
    scale=np.sqrt(np.maximum(degree@(Y*Y)/max(T,EPS),1e-6));Y/=scale
    G=H.T@Y;M=degree@Y;Q=degree@(Y*Y);E=np.maximum(Q-(G*G).sum(0),0);dw=1-hn
    base=np.vstack([np.full(d,T+dw.sum()),M+dw@Y,Q+dw@(Y*Y),E])/(n*n)
    diag_var=np.sum((Y-Y.mean(0))**2,axis=0)/(n*n);diag_var=np.maximum(diag_var*(1-1e-10),0.)
    sel,out,a,b=chosen_pairs(scores,valid,int(c.get('gap_max_pairs',512)));t=np.clip(scores[a],0.,2.);pbase=np.vstack([(base[3,b]-base[3,a])-t*(base[2,b]-base[2,a]),base[2,b]-base[2,a],base[1,b]-base[1,a],base[1,b]+base[1,a]])
    ymax=np.max(abs(Y),axis=0);qmax=ymax*ymax;emax=.5*(Y.max(0)-Y.min(0))**2;R=np.vstack([np.ones(d),ymax,qmax,emax]);RP=np.vstack([np.maximum(emax[a]+t*qmax[b],emax[b]+t*qmax[a]),np.maximum(qmax[a],qmax[b]),ymax[a]+ymax[b],ymax[a]+ymax[b]])
    grid=c.get('prob_grid',[.01,.05,.2]);counts=[max(2,min(int(N*f),int(c.get('prob_pair_cap',120000)))) for f in grid];alpha=float(c.get('confidence_alpha',.05))
    # Union across both sides, all fixed feature/pair quantities, all checkpoints.
    log=math.log(4*max(1,4*d+4*len(a))*len(counts)/alpha);rng=np.random.default_rng(c['seed']+839103);s=np.zeros((4,d));ss=s.copy();ps=np.zeros((4,len(a)));pss=ps.copy();seen=set();used=0;rows=[];arrays={k:[] for k in ('cert_lower','cert_upper','gap_lower','gap_upper','cert_membership','cert_exclusion','independent_membership','independent_exclusion')}
    block=max(1,min(1024,500_000//max(1,d+len(a)),1_000_000//max(1,X.shape[1])))
    def accum(dst,dst2,val,k):
        dst[k]+=val.sum(0);dst2[k]+=(val*val).sum(0)
    for fraction,cap in zip(grid,counts):
        while used<cap:
            z=min(block,cap-used);i=rng.integers(n,size=z);j=rng.integers(n-1,size=z);j+=j>=i
            w=np.exp(-squared_rows(X[i]-X[j])/s2)-np.einsum('ij,ij->i',H[i],H[j]);A=Y[i];B=Y[j]
            m=(A+B)*.5;q=(A*A+B*B)*.5;e=(A-B)**2*.5;w=w[:,None]
            for k,val in enumerate((np.broadcast_to(w,A.shape),w*m,w*q,w*e)):accum(s,ss,val,k)
            if len(a):
                dq=q[:,b]-q[:,a];de=e[:,b]-e[:,a];dm=m[:,b]-m[:,a];sm=m[:,b]+m[:,a]
                for k,val in enumerate((w*(de-t*dq),w*dq,w*dm,w*sm)):accum(ps,pss,val,k)
            seen.update((i.astype(np.int64)*n+j).tolist());used+=z
        l,u=empirical(s,ss,used,R,log);L=base+scale0*l;U=base+scale0*u
        # Additional conservative guards on floating-point accumulation.
        pad=1e-11*np.maximum(1.,np.abs(base)+R);L-=pad;U+=pad;L[0]=np.maximum(L[0],1/n);U[0]=np.minimum(U[0],1.)
        ll,uu=empirical(ps,pss,used,RP,log);pl=pbase+scale0*ll;pu=pbase+scale0*uu;pad=1e-11*np.maximum(1.,abs(pbase)+RP);pl-=pad;pu+=pad
        lo,hi,vl,vu=moments_bounds(L,U,diag_var);lo[~valid]=np.nan;hi[~valid]=np.nan;gl,gh=gap_bounds(L,U,pl,pu,a,b,t,lo,hi,vl,vu)
        st,me,ex,im,ie=decisions(lo,hi,valid,scores,a,b,gl,gh)
        row=dict(cert_kind='gap_cv',cert_policy='paired_residual_intervals',cert_fraction=float(fraction),cert_pair_budget=cap,cert_pairs_evaluated=used,cert_exact_fraction=used/max(1,N),cert_unique_fraction=len(seen)/max(1,N),confidence_level=1-alpha,cert_numeric_only=True,cert_runtime=time.perf_counter()-start,**st)
        if ref is not None:
            ok=valid&np.isfinite(ref);domain=np.array_equal(valid,np.isfinite(ref));k=max(1,int(valid.sum()*.2));truth=set(sets(ref,k));chosen=set(sets(scores,k))
            row.update(reference_domain_match=bool(domain),cert_all_covered=bool(ok.any() and np.all((ref[ok]>=lo[ok]-1e-8)&(ref[ok]<=hi[ok]+1e-8))),
                gap_pair_coverage=float(np.mean((ref[b]-ref[a]>=gl-1e-8)&(ref[b]-ref[a]<=gh+1e-8))) if len(a) and np.all(np.isfinite(ref[np.r_[a,b]])) else None,
                independent_violation=bool(row['independent_cert_top20'] and (not domain or chosen!=truth)),gap_violation=bool(row['gap_cert_top20'] and (not domain or chosen!=truth)),
                gap_membership_violation=bool(domain and (not set(np.flatnonzero(me)).issubset(truth) or set(np.flatnonzero(ex))&truth)),independent_membership_violation=bool(domain and (not set(np.flatnonzero(im)).issubset(truth) or set(np.flatnonzero(ie))&truth)))
        rows.append(row)
        for key,v in zip(arrays,(lo,hi,gl,gh,me,ex,im,ie)):arrays[key].append(v.copy())
    arrays={k:np.stack(v) for k,v in arrays.items()};arrays['gap_pair_ids']=np.column_stack([a,b])
    return rows,arrays
CLFS_V5_EMBED_6_END
if [[ -f "$SRC/gap_v5.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/gap_v5.py"; then echo "[ERROR] Existing source differs: $SRC/gap_v5.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/gap_v5.py"; fi
TMP="$SRC/.plan_v5.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_7_END'
"""Final targeted design. No post-test selection; V4-exposed datasets, new fixed seeds."""
import itertools
BASE=dict(m=512,q=128,k0=8,kmax=8,temp=.15,nmf_steps=50,score_pairs=24000,score_steps=16,score_features=48,kernel_reg=.025,factor_reg=.005,rank_weight=2.,hybrid_steps=16,target_bandwidth=1.,strategy='minibatch',assignment='kernel_nnls')
MAIN=['nystrom','nys_diag','nys_cone','v3_nmf','v4_score','v5_rank','v5_hybrid']
BUDGETS=[64,128]
# Frozen using V4's reported choices, not V5 confirmation results.
FROZEN={64:(256,.50),128:(512,.75)}

def allocate(c,n,share=None):
    c=c.copy();b=int(c['budget_per_row']);B=b*n;m=min(n,int(c.get('m',FROZEN[b][0])));c.update(m=m,budget_bytes=B)
    if c['method'] in ('nystrom','nys_diag','nys_cone'):
        q=min(m,b//8-(1 if c['method']=='nys_diag' else 0))
        if q<1:raise ValueError('budget cannot hold rank one')
        c.update(q=q,k0=0,kmax=0);return c
    share=FROZEN[b][1] if share is None else share
    ptr=4*(n+1);available=B-ptr-12*n;q=min(m,max(1,int(share*available)//(8*m)),available//(8*m))
    if q<1:raise ValueError('budget too small for rank one')
    k=min(m,40,int((B-ptr-8*m*q)//(12*n)));q=min(m,int((B-ptr-12*n*k)//(8*m)))
    if min(k,q)<1:raise ValueError('invalid allocation')
    c.update(q=q,k0=k,kmax=k);return c

def plan(profile,ids):
    A=[]
    def add(st,ds,method,seed,**kw):A.append(BASE|dict(version='5.0.0',stage=st,dataset=str(ds),method=method,seed=seed,n=2000,d=64)|kw)
    if profile=='smoke':
        tiny=dict(n=96,d=12,m=16,q=6,k0=4,kmax=4,nmf_steps=7,score_pairs=900,score_steps=4,score_features=12,hybrid_steps=6,prob_grid=[.02,.1,.2],prob_pair_cap=1800,gap_max_pairs=64)
        for m in MAIN+['exact_block']:add('V51','synthetic',m,17,**tiny)
        for m in ['nys_diag','v5_rank','v5_hybrid','v5_adaptive']:add('V52','synthetic',m,17,**tiny,budget_per_row=128)
        for m in ('v5_rank','v5_hybrid'):add('V53','synthetic',m,17,**tiny,cert_mode='gap_cv')
        for m in ('all','v5_rank','v5_hybrid'):add('V54','synthetic',m,17,**tiny,downstream=True)
        for m in ('nys_cone','v5_hybrid'):add('V55','synthetic',m,17,**tiny,sparse_test=True)
        add('V56','synthetic','v5_hybrid',17,**tiny,scaling=True)
        return A
    if not ids:raise RuntimeError('No local OpenML confirmation datasets')
    held=ids[:12];sub=held[:8];down=held[:6];seeds=[51001,51002]
    for ds,seed,m in itertools.product(held,seeds,MAIN):add('V51',ds,m,seed)
    for ds,seed,b,m in itertools.product(sub,seeds,BUDGETS,['nystrom','nys_diag','nys_cone','v4_score','v5_rank','v5_hybrid','v5_adaptive']):add('V52',ds,m,seed,budget_per_row=b,m=FROZEN[b][0])
    # Same pair draws/union budget for independent and gap-aware intervals, two candidate graph families.
    for ds,seed,m in itertools.product(sub,seeds,['v5_rank','v5_hybrid']):add('V53',ds,m,seed,n=1500,cert_mode='gap_cv',prob_grid=[.01,.05,.2],prob_pair_cap=120000,gap_max_pairs=512)
    # Large feasibility checks (reference separately capped; no claim of empirical coverage without it).
    for ds,seed in itertools.product(['synthetic','covertype'],seeds):add('V53',ds,'v5_hybrid',seed,n=10000,cert_mode='gap_cv',cert_large=True,prob_grid=[.002,.01,.05],prob_pair_cap=120000,gap_max_pairs=512)
    for ds,seed,m in itertools.product(down,seeds,['all','random','variance','exact_block','nystrom','v4_score','v5_rank','v5_hybrid']):add('V54',ds,m,seed,downstream=True)
    for seed,m in itertools.product(seeds,['nystrom','nys_cone','v4_score','v5_rank','v5_hybrid']):
        for d in (1024,4096):add('V55','synthetic',m,seed,n=1500,d=d)
        add('V55','synthetic',m,seed,n=1500,imbalance=50,downstream=True)
    for ds,seed,m in itertools.product(['554','40996','covertype','rcv1'],seeds,['nystrom','nys_diag','nys_cone','v4_score','v5_hybrid']):add('V56',ds,m,seed,n=0,scaling=True)
    return A
CLFS_V5_EMBED_7_END
if [[ -f "$SRC/plan_v5.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/plan_v5.py"; then echo "[ERROR] Existing source differs: $SRC/plan_v5.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/plan_v5.py"; fi
TMP="$SRC/.report_v5.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_8_END'
"""Final V5 tables, matched statistics and compact figures. Avoid log-axis failure for CPU-only VRAM."""
from pathlib import Path
import sys,platform,os,hashlib,traceback,math
import numpy as np
import pandas as pd
import psutil
from scipy.stats import friedmanchisquare

def make_report(profile,frames,OUT,REPORT,VERSION,paired,summary,atomic,log):
    R,D,H,C=frames;folder=OUT/'STATS'/profile;fig=OUT/'FIGURES'/profile;folder.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    for name,f in [('runs',R),('downstream',D),('factor_history',H),('certificate_history',C)]:f.to_csv(folder/f'{name}.csv',index=False)
    if R.empty:log('No jobs registered');return
    r=R[R.status=='done'].copy();pd.crosstab(R.stage,R.status,margins=True).to_csv(folder/'status.csv');pd.crosstab(R.method,R.status,margins=True).to_csv(folder/'reliability.csv');R[R.status.isin(['failed','skipped'])].to_csv(folder/'failures_skips.csv',index=False)
    if r.empty:log('No successful jobs');return
    main=r[r.stage=='V51'];b=r[r.stage=='V52'].copy();scale=r[r.stage=='V56'].copy();rob=r[r.stage=='V55'].copy()
    quality=['spearman','kendall','jaccard_frac_0.2','score_mae','relative_l2','runtime_method','stored_graph_bytes','peak_rss_bytes','peak_vram_bytes','common_features','valid_reference','invalid_score_range','negative_scores','min_degree','raw_nonpositive_degrees','diag_repaired_rows','cone_repaired_rows','spectral_interpolation_relative_error']
    for fr in (r,b,scale):
        for col in ['stored_graph_bytes','peak_rss_bytes','peak_vram_bytes','candidate_buffer_bytes']:
            if col in fr:fr[col.replace('_bytes','_MiB')]=fr[col]/1048576
    if not b.empty:b['actual_bytes_per_row']=b.stored_graph_bytes/b.n_actual
    T={}
    T['main_summary']=summary(main,['method'],quality,dataset_weight=True)
    T['budget_summary']=summary(b,['budget_per_row','method'],quality+['within_budget','actual_bytes_per_row','effective_m','effective_q','effective_k0','adaptive_candidates','adaptive_q','adaptive_k'],dataset_weight=True)
    T['factor_gain']=summary(main[main.method.isin(['v4_score','v5_rank'])],['method'],['initial_spearman','delta_spearman','initial_jaccard','delta_jaccard','score_accepted','mse_train_initial','mse_train_final','mse_audit_initial','mse_audit_final','rank_audit_initial','rank_audit_final','rank_pairs_train'],dataset_weight=True)
    T['scaling_summary']=summary(scale,['dataset','n_actual','device','method'],['runtime_method','stored_graph_MiB','peak_rss_MiB','peak_vram_MiB','peak_rss_increment_bytes','raw_nonpositive_degrees','invalid_score_range'])
    T['robustness_summary']=summary(rob,['dataset','d','imbalance','method'],quality,dataset_weight=True)
    if not C.empty:
        if 'cert_large' not in C:C['cert_large']=False
        C['cert_large']=C.cert_large.map(lambda x:bool(x) if pd.notna(x) else False)
        cols=['cert_pairs_evaluated','cert_exact_fraction','cert_unique_fraction','cert_all_covered','gap_pair_coverage','cert_mean_width','cert_applicable','independent_cert_top20','gap_cert_top20','independent_identified_top20','gap_identified_top20','independent_decision_fraction','gap_decision_fraction','gap_new_forward_edges','gap_new_reverse_edges','gap_tested_edges','gap_membership_count','gap_exclusion_count','gap_violation','independent_violation','gap_membership_violation','independent_membership_violation','cert_runtime']
        keys=['method','n','cert_large','cert_fraction'];T['certificate_summary']=summary(C,keys,cols)
        cc=['independent_cert_top20','gap_cert_top20','independent_identified_top20','gap_identified_top20','gap_violation','independent_violation','gap_membership_violation','independent_membership_violation'];cc=[z for z in cc if z in C]
        a=C.copy()
        for z in cc:a[z]=pd.to_numeric(a[z],errors='coerce')
        g=a.groupby(keys,dropna=False);z=g[cc].sum(min_count=1);z['runs']=g.size();T['certificate_counts']=z.reset_index()
    if not D.empty:T['downstream_summary']=summary(D,['stage','classifier','fraction','method'],['macro_f1','balanced_accuracy','minority_recall','nmi','ari','micro_f1','hamming_loss','cluster_accuracy'],dataset_weight=True)
    for name,t in T.items():t.to_csv(folder/f'{name}.csv',index=False)
    # Dataset-level paired tests. Holm within each focal-method/metric/config family (as in V4).
    def tests(z,metrics,unit,bases,tag):
        v=[]
        for base in bases:
            if base not in z.method.unique():continue
            for metric in metrics:
                for q in paired(z,metric,unit,base=base):
                    if metric in ('score_mae','runtime_method','hamming_loss'):
                        q['better_datasets']=q['losses'];q['worse_datasets']=q['wins']
                    else:q['better_datasets']=q['wins'];q['worse_datasets']=q['losses']
                    v.append(q|tag)
        return v
    mets=['spearman','jaccard_frac_0.2','score_mae'];pairs=tests(main,mets,['dataset','seed'],['v5_rank','v5_hybrid'],{}) if not main.empty else []
    pd.DataFrame(pairs).to_csv(folder/'paired_main.csv',index=False)
    bt=[]
    if not b.empty:
        for B,z in b.groupby('budget_per_row'):
            bt+=tests(z,mets+['runtime_method'],['dataset','seed'],['v5_rank','v5_hybrid','v5_adaptive'],{'budget_per_row':B})
    pd.DataFrame(bt).to_csv(folder/'paired_budget.csv',index=False)
    dt=[]
    if not D.empty:
        for (stage,clf,frac),z in D.groupby(['stage','classifier','fraction']):
            dt+=tests(z,['macro_f1','balanced_accuracy','minority_recall','nmi','ari'],['dataset','seed'],['v5_rank','v5_hybrid'],dict(stage=stage,classifier=clf,fraction=frac))
    pd.DataFrame(dt).to_csv(folder/'paired_downstream.csv',index=False)
    # Friedman restricted to complete matched cases: no imputation of failed baselines.
    fr=[]
    for metric in mets[:2]:
        if metric not in main:continue
        z=main.pivot_table(index=['dataset','seed'],columns='method',values=metric).dropna().groupby(level=0).mean()
        if len(z)>=3 and z.shape[1]>=3:
            ans=friedmanchisquare(*[z[q] for q in z]);fr.append(dict(metric=metric,datasets=len(z),methods=z.shape[1],statistic=ans.statistic,p=ans.pvalue))
    pd.DataFrame(fr).to_csv(folder/'friedman.csv',index=False)
    # All panels with guards for no positive values; each figure isolated.
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.facecolor':'#FAF8F2','axes.facecolor':'#FCF8F1','font.size':12,'axes.labelsize':13,'axes.titlesize':15,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42});cmap=plt.get_cmap('viridis');errors=[]
    def save(f,name):
        try:f.tight_layout();f.savefig(fig/f'{name}.pdf',bbox_inches='tight');f.savefig(fig/f'{name}.png',dpi=180,bbox_inches='tight')
        except Exception as e:errors.append((name,str(e)));log(f'FIGURE ERROR {name}: {e}')
        finally:plt.close(f)
    def bar(tab,field,name):
        if tab.empty or field not in tab:return
        z=tab[['method',field]].dropna().sort_values(field)
        if z.empty:return
        f,a=plt.subplots(figsize=(8,4.6));a.barh(z.method,z[field],color=cmap(np.linspace(.18,.85,len(z))));a.set_xlabel(field);a.grid(axis='x',alpha=.15);save(f,name)
    for metric in mets:bar(T['main_summary'],metric,'01_main_'+metric)
    g=T['budget_summary']
    if not g.empty:
        for metric in mets+['actual_bytes_per_row','runtime_method']:
            if metric not in g:continue
            f,a=plt.subplots(figsize=(8,4.6))
            for i,(m,z) in enumerate(g.groupby('method')):
                z=z.sort_values('budget_per_row');a.plot(z.budget_per_row,z[metric],'o-',label=m,color=cmap(.10+.8*i/max(1,g.method.nunique()-1)))
            a.set(xscale='log',xlabel='Graph storage budget (bytes/sample)',ylabel=metric);a.legend(fontsize=8);save(f,'02_budget_'+metric)
    if 'certificate_summary' in T:
        g=T['certificate_summary'];g=g[~g.cert_large]
        for metric in ['cert_top20','decision_fraction','identified_top20']:
            f,a=plt.subplots(figsize=(8,4.6))
            for i,(m,z) in enumerate(g.groupby('method')):
                z=z.sort_values('cert_fraction')
                for kind,ls in [('independent','--'),('gap','-')]:
                    col=kind+'_'+metric
                    if col in z:a.plot(z.cert_exact_fraction,z[col],ls,marker='o',label=f'{m}: {kind}',color=cmap(.2+.55*i/max(1,g.method.nunique()-1)))
            a.set(xlabel='Pair draws / ordered pairs',ylabel=metric);a.legend(fontsize=8);save(f,'03_cert_'+metric)
    if not scale.empty:
        for field in ['runtime_method','stored_graph_MiB','peak_rss_MiB','peak_vram_MiB']:
            if field not in scale:continue
            z=scale.groupby(['dataset','method'],dropna=False)[field].mean().unstack()
            if z.dropna(how='all').empty:continue
            f,a=plt.subplots(figsize=(10,5));z.plot.bar(ax=a,color=cmap(np.linspace(.12,.85,len(z.columns))),width=.8)
            vals=z.to_numpy(float)
            if np.any(np.isfinite(vals)&(vals>0)):a.set_yscale('log')
            a.set_ylabel(field);a.set_xlabel('Dataset');a.tick_params(axis='x',rotation=20);a.legend(fontsize=8);save(f,'04_scale_'+field)
    if 'downstream_summary' in T:
        z=T['downstream_summary'];z=z[(z.stage=='V54')&(z.fraction==.25)]
        for clf,h in z.groupby('classifier'):bar(h,'nmi' if clf=='kmeans' else 'macro_f1','05_downstream_'+clf)
    atomic(REPORT/f'figure_status_{profile}.json',{'errors':errors})
    import importlib.metadata as md
    mods={}
    for name in ['numpy','scipy','scikit-learn','pandas','joblib','psutil','matplotlib','torch']:
        try:mods[name]=md.version(name)
        except md.PackageNotFoundError:mods[name]=None
    atomic(REPORT/f'environment_{profile}.json',dict(version=VERSION,python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),ram=psutil.virtual_memory().total,packages=mods,script_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},certificate='probabilistic simultaneous empirical Bernstein per run; guarded float64; not deterministic',evaluation='previously exposed dataset partition, new fixed seeds, allocation chosen by independent probes',profiling='full method wall time, fresh scale workers; memory for stored representation separate from RSS/VRAM'))
    log(f'STATS {folder} ({len(r)} completed)');log(f'FIGURES {fig} ({len(errors)} figure errors)')
    print(pd.crosstab(R.stage,R.status,margins=True).to_string())
    for name,cols in [
        ('main_summary',['method','spearman','jaccard_frac_0.2','score_mae','runtime_method','invalid_score_range','runs','datasets']),
        ('factor_gain',['method','initial_spearman','delta_spearman','initial_jaccard','delta_jaccard','score_accepted','mse_audit_initial','mse_audit_final','rank_audit_initial','rank_audit_final','runs']),
        ('budget_summary',['budget_per_row','method','spearman','jaccard_frac_0.2','score_mae','actual_bytes_per_row','within_budget','effective_q','effective_k0','runs','datasets']),
        ('certificate_summary',['method','n','cert_fraction','cert_exact_fraction','independent_cert_top20','gap_cert_top20','independent_decision_fraction','gap_decision_fraction','gap_pair_coverage','gap_new_forward_edges','gap_new_reverse_edges','gap_violation','runs']),
        ('scaling_summary',['dataset','n_actual','device','method','runtime_method','stored_graph_MiB','peak_rss_MiB','peak_vram_MiB','runs']),
        ('downstream_summary',['stage','classifier','fraction','method','macro_f1','balanced_accuracy','minority_recall','nmi','runs'])]:
        if name not in T or T[name].empty:continue
        z=T[name]
        if name=='downstream_summary':z=z[z.fraction.isin([.25,1.])]
        print('\n===',name,'===\n',z[[c for c in cols if c in z]].to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    if pairs:
        pp=pd.DataFrame(pairs);cols=['base','other','metric','datasets','matched_pairs','mean_delta','ci95_low','ci95_high','p_holm']
        print('\n=== paired_main ===\n',pp[cols].to_string(index=False,float_format=lambda x:f'{x:.5g}'))

    if bt:
        pp=pd.DataFrame(bt);keep=((pp.base=='v5_rank')&(pp.other=='v4_score'))|((pp.base=='v5_hybrid')&(pp.other.isin(['nystrom','nys_cone','nys_diag'])))|((pp.base=='v5_adaptive')&(pp.other=='v5_hybrid'));cols=['budget_per_row','base','other','metric','datasets','mean_delta','ci95_low','ci95_high','p_holm']
        print('\n=== paired_budget (targeted comparisons) ===\n',pp.loc[keep,cols].to_string(index=False,float_format=lambda x:f'{x:.5g}'))
CLFS_V5_EMBED_8_END
if [[ -f "$SRC/report_v5.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/report_v5.py"; then echo "[ERROR] Existing source differs: $SRC/report_v5.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/report_v5.py"; fi
TMP="$SRC/.clfs_v5.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_9_END'
#!/usr/bin/env python3
"""Resumable, fully local CLFS V5 study. All outputs live under CLFS_ROOT/V5."""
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
from core_v5 import run_rank
from core_v4 import metrics,sets,sync,sigma2,exact
from gap_v5 import gap_certificate
from plan_v5 import plan as make_plan, allocate as budget, BASE, BUDGETS, FROZEN
ROOT=data.ROOT; OUT=ROOT/'V5'; RESULTS=OUT/'results'; ARR=OUT/'arrays'; REF=OUT/'reference_cache'; REPORT=OUT/'reports'; DB=OUT/'queue.sqlite'; VERSION='5.0.0';
for p in (RESULTS,ARR,REF,REPORT):p.mkdir(parents=True,exist_ok=True)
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

def plan(profile,phase='all'):
    _,held=split();return make_plan(profile,held)

def initialize(profile):
    rows=plan(profile);db=conn()
    for c in rows:
        c=c|dict(profile=profile); db.execute('insert or ignore into jobs(id,profile,stage,cfg,state) values(?,?,?,?,?)',(key(c),profile,c['stage'],json.dumps(c,sort_keys=True),'pending'))
    db.commit();atomic(REPORT/f'plan_{profile}.json',rows);log(f'{profile}: {len(rows)} configurations')
    if profile=='full':
        t,h=split();atomic(REPORT/'dataset_split.json',dict(tuning=t,confirmation=h,used_confirmation=h[:12],previously_exposed=True,frozen_budgets=FROZEN,new_seeds=[51001,51002]))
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
    ds=c['dataset']; cfg=c.copy();cfg['stage']='E06' if c.get('scaling') else 'E09' if 'imbalance' in c else 'V5';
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


def certificate_run(x,cfg,r,ref):
    rows,arrays=gap_certificate(x,r['scores'],r['bandwidth'],cfg,r.pop('_cert_Z'),r.pop('_cert_P'),ref)
    r.update(cert_history=rows,cert_runtime_total=rows[-1]['cert_runtime'],**arrays)

def execute(c,requested):
    rid=key(c);base=c|dict(run_id=rid,status='done',requested_device=requested);t=time.perf_counter()
    try:
        if c.get('multilabel'):
            if not (data.DATA/'large/rcv1/X.npz').exists():raise Skip('RCV1 unavailable locally')
            raw=y=None
        else:raw,y=sample(c)
        if c.get('downstream'):r=eval_downstream(raw,y,c,requested)
        else:
            x,_=data.preprocess(raw);x0=x;x=perturb(x,c)
            if c.get('sparse_test'):x=sp.csr_matrix(x)
            n,d=x.shape;dev=backend(requested,x);base.update(n_actual=n,n_features=d,device=dev,sparse=bool(sp.issparse(x)))
            if 'cert_mode' in c and n*d>4_000_000:raise Skip('declared dense certificate workspace cap (4 million entries)')
            if c['method']=='exact_dense' and n>2500:raise Skip('dense reference cap 2500')
            if c['method'].startswith('exact') and (n>25000 or n*n*d>35_000_000_000):raise Skip('quadratic reference work cap')
            cfg=budget(c,n) if c.get('budget_per_row') else c.copy();base.update(effective_m=min(n,cfg['m']),effective_q=cfg['q'],effective_k0=cfg['k0'],effective_kmax=cfg['kmax'])
            r=measure(x,cfg,dev)
            if 'scores' in r:
                sr=r['scores'];r.setdefault('invalid_score_range',int(((sr<-1e-8)|(sr>2+1e-8)).sum()));r.setdefault('negative_scores',int((sr<-1e-8).sum()))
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
            if 'cert_mode' in c:certificate_run(x,cfg,r,ref)
            if 'initial_scores' in r and ref is not None and r.get('initial_jaccard') is not None and r.get('jaccard_frac_0.2') is not None:r['delta_jaccard']=r['jaccard_frac_0.2']-r['initial_jaccard']
        arrays={k:r.pop(k) for k in ['scores','initial_scores','cert_lower','cert_upper','cert_membership','cert_exclusion','gap_lower','gap_upper','gap_pair_ids','independent_membership','independent_exclusion'] if k in r};p=ARR/f'{rid}.npz';tmp=p.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,p)
        for k in ['degree','variance','mean','energy','W','nearest_anchor','nearest_dist2']:r.pop(k,None)
        # Old V2 history contains score vectors; avoid huge redundant JSON.
        if isinstance(r.get('history'),list):r['history']=[{k:v for k,v in h.items() if k!='scores'} for h in r['history']]
        base.update(r,array_file=str(p.relative_to(OUT)),wall_total_seconds=time.perf_counter()-t)
    except Skip as e:base.update(status='skipped',reason=str(e))
    except Exception as e:base.update(status='failed',reason=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
    atomic(RESULTS/f'{rid}.json',base);return rid,base['status'],base.get('reason','')

def status(profile):
    db=conn();print('\n=== V5 STATUS',profile,'===',flush=True)
    for stage,state,count in db.execute('select stage,state,count(*) from jobs where profile=? group by stage,state order by stage,state',(profile,)):print(f'{stage:8} {state:9} {count:6}',flush=True)
    print('FAILURE / SKIP SUMMARY',flush=True)
    for count,err in db.execute("select count(*),error from jobs where profile=? and state in ('failed','skipped') group by error order by count(*) desc",(profile,)):print(f'{count:5} | {err}',flush=True)

def run(profile,phase,workers,device,stages=None):
    # Single coordinator per project; interruption leaves resumable running records.
    with (OUT/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);db=conn(); q='profile=?';args=[profile]
        if phase=='tune':q+=" and stage='TUNE'"
        elif phase=='confirm':q+=" and stage!='V56'"
        elif phase=='scale':q+=" and stage='V56'"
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
    out=[];down=[];hist=[];cert=[];db=conn()
    for rid,state,cfg,error in db.execute('select id,state,cfg,error from jobs where profile=?',(profile,)):
        p=RESULTS/f'{rid}.json';r=json.loads(p.read_text()) if p.exists() else json.loads(cfg)|dict(run_id=rid,status=state,reason=error)
        if r.get('status')!=state:r['status']=state;r['reason']=error
        base={k:v for k,v in r.items() if not isinstance(v,(list,dict)) and k!='traceback'}
        if isinstance(r.get('timing'),dict):base.update({'timing_'+k:v for k,v in r['timing'].items()})
        out.append(base)
        for dest,k in [(down,'downstream'),(hist,'history'),(cert,'cert_history')]:
            v=r.get(k);dest.extend(base|z for z in v if isinstance(z,dict)) if isinstance(v,list) and state=='done' else None
    return tuple(pd.DataFrame(v) for v in [out,down,hist,cert])

def summary(f,keys,cols,dataset_weight=False):
    if f.empty:return pd.DataFrame()
    cols=[x for x in cols if x in f];keys=[x for x in keys if x in f]
    if not cols or not keys:return pd.DataFrame()
    f=f.copy()
    for x in cols:f[x]=pd.to_numeric(f[x],errors='coerce')
    g=f.groupby(keys,dropna=False);r=g[cols].mean();r['runs']=g.size()
    if dataset_weight and 'dataset' in f and 'dataset' not in keys:
        a=f.groupby(['dataset']+keys,dropna=False)[cols].mean().reset_index();r=a.groupby(keys,dropna=False)[cols].mean();r['runs']=g.size();r['datasets']=a.groupby(keys,dropna=False).size()
    return r.reset_index()

def report(profile):
    from report_v5 import make_report
    make_report(profile,collect(profile),OUT,REPORT,VERSION,paired,summary,atomic,log)

def cli():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['init','run','status','retry','report','plan']);p.add_argument('--profile',choices=['smoke','full'],default='full');p.add_argument('--phase',choices=['confirm','scale','all'],default='all');p.add_argument('--workers',type=int,default=4);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--stages');a=p.parse_args()
    if a.command=='init':initialize(a.profile)
    elif a.command=='run':run(a.profile,a.phase,max(1,a.workers),a.device,a.stages)
    elif a.command=='status':status(a.profile)
    elif a.command=='report':report(a.profile)
    elif a.command=='plan':
        from collections import Counter
        z=plan(a.profile);print(Counter(v['stage'] for v in z));print('TOTAL',len(z));assert len({key(v) for v in z})==len(z)
    elif a.command=='retry':
        with (OUT/'runner.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);db=conn();db.execute("update jobs set state='pending',error=null where profile=? and state='failed'",(a.profile,));db.commit();status(a.profile)
if __name__=='__main__':cli()
CLFS_V5_EMBED_9_END
if [[ -f "$SRC/clfs_v5.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/clfs_v5.py"; then echo "[ERROR] Existing source differs: $SRC/clfs_v5.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/clfs_v5.py"; fi
TMP="$SRC/.selftest_v5.py.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_10_END'
"""Numerical gradient, graph positivity, explicit score equivalence, direct gap algebra and budget tests."""
import argparse
import numpy as np
import scipy.sparse as sp
from scipy.optimize import check_grad
from scipy.spatial.distance import cdist
from core_v3 import exact,sigma2,factor,sets
from core_v4 import features_stats,score_and_gradient
from core_v5 import cone_project,h_score,rank_pairs,objective,score_vjp,run_rank
from gap_v5 import gap_bounds,moments_bounds,gap_certificate,decisions
from plan_v5 import BASE,allocate,FROZEN
def test(device='cpu'):
    rng=np.random.default_rng(42);n=80;X=rng.normal(size=(n,9));X[:,0]=X[:,1]*.6+rng.normal(scale=.02,size=n);s2=sigma2(X,77);Z=sp.csr_matrix(rng.uniform(.05,1,(n,12)));P=rng.uniform(.05,.5,(12,5));stats=features_stats(Z,X);target=rng.uniform(.5,1.3,9);pairs=rank_pairs(target)
    def f(z):return objective(score_and_gradient(z.reshape(P.shape),stats),target,pairs,2.)[0]
    def g(z):
        W=z.reshape(P.shape);return score_vjp(W,stats,objective(score_and_gradient(W,stats),target,pairs,2.)[1]).ravel()
    err=check_grad(f,g,P.ravel());assert err<2e-5,err
    F=cone_project(rng.normal(size=(12,5)));assert np.min(F@F.T)>=-1e-10;Q=Z@F;W=Q@Q.T;assert W.min()>=-1e-10 and np.all(W.sum(1)>0)
    def explicit(X,W):
        degree=W.sum(1);mu=degree@X/degree.sum();return .5*(W[:,:,None]*(X[:,None]-X[None,:])**2).sum((0,1))/(degree@(X-mu)**2)
    np.testing.assert_allclose(factor(X,Z,F,device=device)['scores'],explicit(X,W),rtol=1e-8,atol=1e-10)
    Q=rng.normal(size=(n,5));W=Q@Q.T;delta=np.maximum(0.,1-W.sum(1));W+=np.diag(delta)
    for Y in [X,sp.csr_matrix(X)]:np.testing.assert_allclose(h_score(Y,Q,delta)['scores'],explicit(X,W),rtol=1e-8,atol=1e-9)
    # Degenerate moment intervals: direct algebra reduces exactly to score differences.
    W=np.exp(-cdist(X,X,'sqeuclidean')/s2);D=W.sum(1);Y=X-X.mean(0);T=D.sum();M=D@Y;Q=D@(Y*Y);E=Q-(Y*(W@Y)).sum(0)
    v=(Q-M*M/T)/(n*n);s=E/(n*n)/v;L=np.vstack([np.full(len(M),T),M,Q,E])/(n*n);a=np.array([0,2,4,6]);b=np.array([1,3,5,8]);t=np.array([.3,.7,.9,1.]);p=np.vstack([L[3,b]-L[3,a]-t*(L[2,b]-L[2,a]),L[2,b]-L[2,a],L[1,b]-L[1,a],L[1,b]+L[1,a]])
    lo,hi,vl,vu=moments_bounds(L,L,np.zeros(len(M)));gl,gh=gap_bounds(L,L,p,p,a,b,t,lo,hi,vl,vu)
    np.testing.assert_allclose(gl,s[b]-s[a],atol=1e-10);np.testing.assert_allclose(gh,s[b]-s[a],atol=1e-10)
    # Exact comparisons permit full candidate verification even with vacuous independent intervals.
    S=np.array([.1,.2,.3,.4,.5]);a=np.repeat(0,4);b=np.arange(1,5);z,*_=decisions(np.zeros(5),np.ones(5)*2,np.ones(5,bool),S,a,b,S[b]-S[a],S[b]-S[a]);assert z['gap_cert_top20'] and not z['independent_cert_top20'] and z['gap_decision_fraction']==1.
    c=BASE|dict(seed=77,m=16,q=6,k0=4,kmax=4,nmf_steps=8,score_steps=4,score_pairs=1000,hybrid_steps=6,cert_mode='gap_cv',prob_grid=[.02,.1,.2],prob_pair_cap=1800,gap_max_pairs=64)
    ref=exact(X,s2,device)['scores']
    for method in ('v5_rank','v5_hybrid'):
        for A,dev in [(X,device),(sp.csr_matrix(X),'cpu')]:
            r=run_rank(A,c|dict(method=method),dev);assert np.all(r['degree']>0);assert np.isfinite(r['scores']).all();assert r['invalid_score_range']==0
            rows,arr=gap_certificate(A,r['scores'],r['bandwidth'],c,r['_cert_Z'],r['_cert_P'],ref)
            for row in rows:
                assert row['cert_pairs_evaluated']<=row['cert_pair_budget'];assert row['gap_decision_fraction']+1e-12>=row['independent_decision_fraction'];assert not row['gap_membership_violation'] and not row['gap_violation'];assert row['cert_all_covered']
            assert np.all(arr['gap_lower']<=arr['gap_upper'])
    for method in ('nys_diag','nys_cone'):
        for A,dev in [(X,device),(sp.csr_matrix(X),'cpu')]:
            r=run_rank(A,c|dict(method=method),dev);assert np.all(r['degree']>0) and np.isfinite(r['scores']).all()
            if method=='nys_cone':assert r['invalid_score_range']==0
    for n in (80,1500,10000):
        for B,(m,share) in FROZEN.items():
            for method in ('nystrom','nys_diag','nys_cone','v5_rank','v5_hybrid','v5_adaptive'):
                for share in (.25,.5,.75):
                    a=allocate(dict(method=method,budget_per_row=B,m=m),n,share)
                    size=8*n*(a['q']+(method=='nys_diag')) if method.startswith('nys') else 12*n*a['k0']+4*(n+1)+8*a['m']*a['q']
                    assert size<=n*B
    cc=allocate(c|dict(method='v5_adaptive',budget_per_row=128),len(X));r=run_rank(X,cc,device);assert r['stored_graph_bytes']<=128*len(X)
    print(f'PASS {device}: gradient={err:.3g}, cone positivity, signed diagonal baseline, direct gap algebra, coverage, partial certificates, adaptive budgets')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args();test('cpu')
    if a.device!='cpu':
        try:import torch
        except ImportError:torch=None
        if torch is not None and torch.cuda.is_available():test('cuda')
        elif a.device=='cuda':raise RuntimeError('CUDA requested but unavailable')
CLFS_V5_EMBED_10_END
if [[ -f "$SRC/selftest_v5.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/selftest_v5.py"; then echo "[ERROR] Existing source differs: $SRC/selftest_v5.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/selftest_v5.py"; fi
TMP="$SRC/.README.md.install.$$"
cat > "$TMP" <<'CLFS_V5_EMBED_11_END'
# CLFS V5 — final targeted validation

This is a self-contained, last-round experimental study of rank-aware factorization, numerical stabilization, compact spectral interpolation, allocation selection, and gap-aware probabilistic certificates. It does not claim that V5 is superior. Existing V2, V3, and V4 data and results are not overwritten. Uses the existing locally downloaded datasets and environment.

## Execution

Place CLFS_V5_ALL.sh on the server in /home/tahiti/CLFS_Revision and run:

```bash
cd /home/tahiti/CLFS_Revision
bash CLFS_V5_ALL.sh all 4 auto
```

The launcher embeds every source. It uses /home/tahiti/Malashin_Projects/.venv_a100/bin/python by default (override CLFS_PYTHON if necessary); CLFS_ROOT overrides project root and CLFS_THREADS controls BLAS threads per worker. No downloads, pip installations, or new virtual environment. Commands: plan, smoke, all, resume, confirm, scale, status, report, retry, retry-smoke. Optional positional arguments: workers (default 4), auto/cpu/cuda (default auto). Large-scale runs use fresh sequential workers. A CUDA request applies to eligible dense distance/reduction operations, with sparse inputs using CPU. If CUDA memory is constrained, use fewer workers or CPU. Results, logs and CSVs remain available after interruption. Retry requeues failed jobs, without changing completed outputs.

## Fixed design (594 configurations, plus 20 smoke checks)

| Stage | Runs | Purpose |
| --- | ---: | --- |
| V51 | 168 | 12 previously exposed confirmation datasets, 2 new seeds, 7 methods, fixed m=512 q=128 k=8 |
| V52 | 224 | 8 datasets, 2 seeds, 64 and 128 bytes/sample upper storage budgets, 7 methods |
| V53 | 36 | 8 datasets, 2 seeds, 2 candidate models at n<=1500; 4 stress cases at n=10000 |
| V54 | 96 | 6 datasets, 2 seeds, 8 methods; held-out classifiers and clustering |
| V55 | 30 | 1024/4096-dimensional synthetic data and 50:1 imbalance, 2 seeds, 5 methods |
| V56 | 40 | Full MNIST, Fashion-MNIST, Covertype and sparse RCV1, 2 seeds, 5 methods |
| Total | 594 | No further grid search |

Uses the same hash-defined V3/V4 partition and fixed prefix of held-out IDs. Datasets have already been exposed in development; new seeds 51001/51002 are not external blind testing. No new exact-reference hyperparameter search. The 64/128-byte policy values are fixed to V4's reported selections (m=256, share .50 and m=512, share .75); adaptivity within a budget is a separate algorithm. Counts depend on available local datasets and cases may fail/skip under declared caps. Small datasets use all available observations if less than nominal size. Valid cases and failed configurations are reported separately.

## Methods

- nystrom: original signed low-rank Nyström. No silent clipping.
- nys_diag: diagnostic stabilized Nyström; adds diagonal self-loops only where original degree is below 1. This corrects the degree floor but does NOT guarantee nonnegative off-diagonal affinities or nonnegative Laplacian energy. Stores H and dense diagonal correction; reports out-of-range scores.
- nys_cone: dense Nyström followed by Euclidean projection of row factors onto the Lorentz cone (t,v), t >= ||v||. For any two projected rows their dot product is nonnegative by Cauchy-Schwarz, with tiny positive guard. This may trade away accuracy. Rank and budget include the actual represented dense factor.
- v3_nmf and v4_score: the previous baseline implementations embedded without modifying server sources.
- v5_rank: nonnegative sparse assignment and NMF graph as in V4, fixed rank. Optimize exact represented score MSE plus weighted squared pairwise margin violations. Directions and margins are derived from independently sampled kernel-pair target estimates, not the full exact graph. Emphasis is on pairs across the proxy top-20% of the feature pool and the initial graph's full-domain top-20% boundary; no claim of optimizing the exact top-k. Analytic vector-Jacobian product. Training, validation checkpoint gate and audit use separate draws. Kernel and factor regularization retained. Exact scores are only post-hoc evaluation.
- v5_hybrid: cone-projected spectral landmark factor and local nonnegative NNLS projection of streamed cone-projected Nyström sample embeddings. Z remains CSR. P can have signed coordinates, but PP^T and ZPP^TZ^T are entrywise nonnegative (in real arithmetic). Dense sample Nyström embeddings are not retained, only sparse assignment and landmark factor. Reports interpolation error and cone repairs. No guarantee that kernel/score error is smaller.
- v5_adaptive: evaluates up to three joint rank/assignment allocations (.25/.50/.75) under a common upper storage cap, using the same representative budget and independent proxy rank/score validation. Audit is separate, never used for selection. All candidates' cost is included in runtime; final storage only is constrained. No exact reference in selection.

The matched storage cap includes representation arrays (float64 CSR values, int32 indices/indptr, factor; extra dense diagonal for nys_diag). Actual memory and actual effective rank are logged. This is not a bound on total process memory or workspace allocations. Signed repaired scores may be outside the usual nonnegative-graph interval [0,2]; these are counted rather than clipped.

## Gap-aware probabilistic certificate

With the candidate fixed, independent uniform ordered non-diagonal sample pairs estimate residual moments against the exact moments of its bounded low-rank graph. The true kernel has exact self-loops of 1. Rescale the control variate by a common factor so its affinities are in [0,1] and center/scale the features using fixed surrogate moments. Let E be energy, and V=Q-M^2/T the degree-centered variance. For two fixed features a and b, choose t from the candidate score (before drawing certification pairs). Then:

  S_b-S_a = [D + t*C + (t-S_a)*(deltaQ-C)] / V_b,
  D=E_b-E_a-t*(Q_b-Q_a),
  C=(M_b^2-M_a^2)/T.

The paired quantities D, deltaQ, deltaM and sumM are estimated directly, using shared residual draws; intervals propagate via interval multiplication and division. Simultaneous empirical-Bernstein bounds cover the feature moments and pair quantities, both tails and prespecified checkpoint budgets, at family error probability 0.05 per run. Strictly signed gaps prove a relative ordering on the event that the bounds hold. Intersect direct bounds with individual-score difference bounds. For untested pairs, only the individual intervals can establish a strict relation; typically at most 512 cross-boundary pairs are selected before sampling. Count definite predecessors/successors for feature-wise membership and exclusion; the full proposed top-k is certified only if ALL cross-boundary orderings are established. Exact reference is only used for post-hoc coverage and violation checks. Method can abstain.

This is a probabilistic statement conditional on the fixed candidate; not a deterministic certificate and not joint coverage across the entire experiment. Arithmetic is float64 with conservative guards (not formally directed rounding). The report records both individual-only and combined gap decisions using the SAME draws and confidence budget, so their difference measures the extra information from direct pair bounds. Pair-draw fractions may be capped; actual unique fraction is recorded. Exact-reference evaluation is capped at n<=10000 and 35 billion n*n*d work, and certificate feature workspace at 4 million n*d entries. Large reference-free cases are feasibility checks, not demonstrated accuracy or coverage.

## Outputs

V5/queue.sqlite, results JSON, arrays NPZ (scores and all certificate intervals/decisions), reports (plan, dataset split, environment/source hashes, figure status), logs, STATS/{smoke,full}, FIGURES/{smoke,full}. Tables include main_summary, factor_gain, budget_summary, certificate_summary/counts, downstream_summary, robustness_summary, scaling_summary, paired_main/budget/downstream, Friedman, reliability and failures/skips. Paired Wilcoxon comparisons use complete matched dataset/seed cases aggregated by dataset, bootstrap CIs, Holm correction within method/metric/config family; failures are not imputed. For lower-is-better metrics better/worse counts are oriented explicitly. Two seeds and small substudies are important limitations. All downstream preprocessing and feature selection are fitted within training partition; all-feature baseline evaluated separately.

CPU self-tests include finite-difference gradient, projected graph positivity, explicit score equivalence, signed diagonal baseline, exact algebra for pair gap, sample bound coverage on synthetic cases, direct-order logic and adaptive budgets. Full server GPU, timings and actual scientific improvements are not prevalidated. No further variant is required for the study to count scientifically; null or negative findings should be reported.
CLFS_V5_EMBED_11_END
if [[ -f "$SRC/README.md" ]]; then
  if ! cmp -s "$TMP" "$SRC/README.md"; then echo "[ERROR] Existing source differs: $SRC/README.md" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/README.md"; fi
# Source files are embedded above; the existing V2/V3/V4 directories are never used for writes.
export CLFS_ROOT="$ROOT" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CLFS_THREADS:-2}" MKL_NUM_THREADS="${CLFS_THREADS:-2}" OPENBLAS_NUM_THREADS="${CLFS_THREADS:-2}" NUMEXPR_NUM_THREADS="${CLFS_THREADS:-2}"
cd "$ROOT"; mkdir -p V5/logs
B="$SRC/clfs_v5.py"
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
  "$PY" -u "$SRC/selftest_v5.py" --device "$DEVICE" 2>&1 | tee V5/logs/selftest.log
  invoke init --profile smoke
  invoke run --profile smoke --workers 2 --device "$DEVICE" 2>&1 | tee -a V5/logs/smoke.log
  "$PY" - "$ROOT" <<'PY'
import sqlite3,sys
from pathlib import Path
D=sqlite3.connect(Path(sys.argv[1])/'V5/queue.sqlite');r=D.execute("select state,count(*) from jobs where profile='smoke' group by state").fetchall();print('[SMOKE]',r)
if sum(n for s,n in r)!=20 or any(s!='done' for s,n in r):raise SystemExit('Smoke gate failed; full study not started. Inspect V5/logs/smoke.log; retry-smoke will requeue only failures.')
PY
  invoke report --profile smoke 2>&1 | tee -a V5/logs/smoke_report.log
}
initialize(){ invoke init --profile full; }
confirm(){ invoke run --profile full --phase confirm --workers "$WORKERS" --device "$DEVICE" 2>&1 | tee -a V5/logs/confirm.log; }
scale(){ invoke run --profile full --phase scale --workers 1 --device "$DEVICE" 2>&1 | tee -a V5/logs/scale.log; }
report(){ invoke report --profile full 2>&1 | tee -a V5/logs/report.log; }
case "$MODE" in
  all) smoke; initialize; confirm; scale; report ;;
  resume|run) initialize; confirm; scale; report ;;
  smoke) smoke ;;
  retry-smoke) invoke retry --profile smoke; smoke ;;
  plan) invoke plan --profile full ;;
  confirm) initialize; confirm ;;
  scale) initialize; scale; report ;;
  status) invoke status --profile full ;;
  report|stats) report ;;
  retry) invoke retry --profile full; initialize; confirm; scale; report ;;
  *) echo "Usage: $0 all|resume|smoke|retry-smoke|plan|confirm|scale|status|report|retry [workers] [auto|cpu|cuda]" >&2; exit 2 ;;
esac
