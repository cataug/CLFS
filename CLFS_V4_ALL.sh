#!/usr/bin/env bash
set -euo pipefail
ROOT=${CLFS_ROOT:-/home/tahiti/CLFS_Revision}
PY=${CLFS_PYTHON:-/home/tahiti/Malashin_Projects/.venv_a100/bin/python}
MODE=${1:-all}; WORKERS=${2:-4}; DEVICE=${3:-auto}
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid worker count" >&2; exit 2; }
case "$DEVICE" in auto|cpu|cuda) ;; *) echo "Invalid device" >&2; exit 2 ;; esac
SRC="$ROOT/scripts/clfs_v4_release_1a3d87cb7b7c13e1"
mkdir -p "$SRC"
# All sources are embedded; V2 and V3 are not modified.
TMP="$SRC/.v2_core_snapshot.py.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_0_END'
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
CLFS_V4_EMBED_0_END
if [[ -f "$SRC/v2_core_snapshot.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/v2_core_snapshot.py"; then echo "[ERROR] Existing source differs: $SRC/v2_core_snapshot.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/v2_core_snapshot.py"; fi
TMP="$SRC/.data_v3.py.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_1_END'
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
DATA=ROOT/'datasets'; RAW=ROOT/'V4/raw_cache'; LEGACY_RAW=ROOT/'V2/raw_cache'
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
CLFS_V4_EMBED_1_END
if [[ -f "$SRC/data_v3.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/data_v3.py"; then echo "[ERROR] Existing source differs: $SRC/data_v3.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/data_v3.py"; fi
TMP="$SRC/.core_v3.py.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_2_END'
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
CLFS_V4_EMBED_2_END
if [[ -f "$SRC/core_v3.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/core_v3.py"; then echo "[ERROR] Existing source differs: $SRC/core_v3.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/core_v3.py"; fi
TMP="$SRC/.core_v4.py.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_3_END'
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
CLFS_V4_EMBED_3_END
if [[ -f "$SRC/core_v4.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/core_v4.py"; then echo "[ERROR] Existing source differs: $SRC/core_v4.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/core_v4.py"; fi
TMP="$SRC/.cert_v4.py.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_4_END'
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
CLFS_V4_EMBED_4_END
if [[ -f "$SRC/cert_v4.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/cert_v4.py"; then echo "[ERROR] Existing source differs: $SRC/cert_v4.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/cert_v4.py"; fi
TMP="$SRC/.plan_v4.py.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_5_END'
"""Frozen targeted experiment design. V3's original tuning partition is reused, V4 seeds are new."""
import itertools
BASE=dict(m=512,q=128,k0=8,kmax=8,temp=.15,nmf_steps=50,steps=4,probes=12000,gate=.00001,se_multiplier=1.,target_bandwidth=1.,strategy='minibatch',assignment='kernel_nnls',score_pairs=24000,score_steps=16,score_features=48,kernel_reg=.025,factor_reg=.005)
POLICIES=[(128,.25),(256,.50),(512,.25),(512,.75)]
BUDGETS=[64,128,256,512]
MAIN=['nystrom','v3_nmf','v3_full','v4_score','v4_ungated']

def budget(c,n):
    p=int(c['budget_policy']);m,share=POLICIES[p];m=min(n,m);B=int(c['budget_per_row']*n);c=c.copy();c.update(m=m,budget_bytes=B)
    if c['method']=='nystrom':
        q=min(m,B//(8*n));
        if q<1:raise ValueError('budget cannot hold rank one')
        c.update(q=int(q),k0=0,kmax=0);return c
    pointer=4*(n+1);available=B-pointer-12*n
    q=min(m,max(1,int(share*available)//(8*m)))
    q=min(q,available//(8*m))
    if q<1:raise ValueError('budget cannot hold a positive sparse representation')
    k=min(m,40,int((B-pointer-8*m*q)//(12*n)))
    q=min(m,int((B-pointer-12*n*k)//(8*m)))
    if min(k,q)<1:raise ValueError('invalid budget configuration')
    c.update(q=q,k0=k,kmax=k);return c

def plan(profile,phase,tune,confirm,frozen=None):
    A=[]
    def add(st,ds,method,seed,**kw):A.append(BASE|dict(version='4.0.0',stage=st,dataset=str(ds),method=method,seed=seed,n=2000,d=64)|kw)
    if profile=='smoke':
        tiny=dict(n=96,d=12,m=16,q=6,k0=4,kmax=4,nmf_steps=7,score_pairs=500,score_steps=4,score_features=10,cert_blocks=96,cert_leaf=5,cert_grid=[0.,.1,.2,1.],prob_grid=[.02,.1,.2],prob_pair_cap=2000)
        for m in MAIN+['exact_block']:add('V41','synthetic',m,17,**tiny)
        for kind in ['hierarchical_boundary','hierarchical_geometric','probabilistic','probabilistic_cv','legacy_v3']:add('V42','synthetic','v4_score',17,**tiny,cert_mode=kind)
        for m in ['nystrom','v3_nmf','v4_score']:add('V43','synthetic',m,17,**tiny,budget_per_row=256,budget_policy=0)
        for m in ['all','variance','random','v4_score']:add('V44','synthetic',m,17,**tiny,downstream=True)
        add('V45','synthetic','v4_score',17,**tiny,sparse_test=True);add('V46','synthetic','v4_score',17,**tiny,scaling=True);return A
    if not tune or not confirm:raise RuntimeError('Need at least two local OpenML datasets')
    tune=tune[:6];held=confirm[:24];sub=held[:12];seeds=[41001,41002]
    if phase=='tune':
        for ds,seed,b,p in itertools.product(tune,[40101,40102],BUDGETS,range(len(POLICIES))):add('TUNE',ds,'v4_score',seed,n=1500,budget_per_row=b,budget_policy=p)
        return A
    if frozen is None:raise RuntimeError('Freeze policies on tuning data first')
    for ds,seed,m,(lm,q) in itertools.product(held,seeds,MAIN,[(256,64),(512,128)]):add('V41',ds,m,seed,m=lm,q=q)
    # All certificate policies see the same candidate and kernel. All budgets retained in one job trajectory.
    for ds,seed,n,kind in itertools.product(sub,seeds,[500,1500],['hierarchical_boundary','hierarchical_geometric','probabilistic','probabilistic_cv','legacy_v3']):add('V42',ds,'v4_score',seed,n=n,cert_mode=kind,cert_grid=[0.,.02,.1,.2],prob_grid=[.002,.01,.05,.2])
    # Full-pair diagnostics separately labelled, not mixed with scalable certificate results.
    for ds,seed in itertools.product(sub[:4],seeds):add('V42',ds,'v4_score',seed,n=300,cert_mode='hierarchical_boundary',cert_grid=[0.,.2,1.],cert_diagnostic=True,cert_pair_cap=200000,cert_blocks=4096,cert_leaf=8)
    # Larger certificate stress test; 50k cases deliberately have no exact-score reference.
    for ds,seed,n,kind in itertools.product(['covertype','synthetic'],seeds,[10000,50000],['hierarchical_boundary','probabilistic_cv']):add('V42',ds,'v4_score',seed,n=n,cert_mode=kind,cert_large=True,cert_grid=[0.,.02,.1,.2],prob_grid=[.002,.01,.05,.2])
    for ds,seed,b,m in itertools.product(sub,seeds,BUDGETS,['nystrom','v3_nmf','v4_score']):add('V43',ds,m,seed,n=2000,budget_per_row=b,budget_policy=int(frozen['policies'][str(b)]))
    for ds,seed,m in itertools.product(sub,seeds,['all','random','variance','exact_block','nystrom','v3_nmf','v4_score']):add('V44',ds,m,seed,downstream=True)
    for m,seed in itertools.product(['nystrom','v3_nmf','v4_score'],seeds):
        add('V44','rcv1',m,seed,n=3000,downstream=True,multilabel=True)
    for m,seed,l in itertools.product(['nystrom','v3_nmf','v4_score'],seeds,[0.,.5,1.]):add('V45','synthetic',m,seed,geometry='outliers',severity=l)
    for m,seed,d in itertools.product(['nystrom','v3_nmf','v4_score'],seeds,[64,1024,4096]):add('V45','synthetic',m,seed,n=1500,d=d)
    for ds,seed,m,l in itertools.product(sub[:3],seeds,['nystrom','v3_nmf','v4_score'],[.1,.5]):add('V45',ds,m,seed,n=1500,noise='gaussian',noise_level=l)
    for m,seed,r in itertools.product(['nystrom','v3_nmf','v4_score'],seeds,[1,10,50]):add('V45','synthetic',m,seed,imbalance=r,downstream=True)
    for ds,seed,m in itertools.product(['554','40996','40923','40927','23517','covertype','rcv1','synthetic'],seeds,['nystrom','v3_nmf','v4_score']):
        for n in [2500,10000,250000 if ds=='synthetic' else 0]:add('V46',ds,m,seed,n=n,scaling=True)
    return A
CLFS_V4_EMBED_5_END
if [[ -f "$SRC/plan_v4.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/plan_v4.py"; then echo "[ERROR] Existing source differs: $SRC/plan_v4.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/plan_v4.py"; fi
TMP="$SRC/.clfs_v4.py.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_6_END'
#!/usr/bin/env python3
"""Resumable, fully local CLFS V4 study. All outputs live under CLFS_ROOT/V4."""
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
from core_v4 import run_rank,metrics,sets,sync,sigma2,exact
from core_v3 import interval_certificate as legacy_certificate
from cert_v4 import hierarchical,probabilistic,probabilistic_cv,certificate_stats,normalized
from plan_v4 import plan as make_plan, budget, BASE, POLICIES, BUDGETS
ROOT=data.ROOT; OUT=ROOT/'V4'; RESULTS=OUT/'results'; ARR=OUT/'arrays'; REF=OUT/'reference_cache'; REPORT=OUT/'reports'; DB=OUT/'queue.sqlite'; VERSION='4.0.0';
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

def plan(profile,phase,chosen=None):
    a,b=split();return make_plan(profile,phase,a,b,chosen)
def initialize(profile,phase,chosen=None):
    rows=plan(profile,phase,chosen); db=conn()
    for c in rows:
        c=c|dict(profile=profile); db.execute('insert or ignore into jobs(id,profile,stage,cfg,state) values(?,?,?,?,?)',(key(c),profile,c['stage'],json.dumps(c,sort_keys=True),'pending'))
    db.commit();atomic(REPORT/f'plan_{profile}_{phase}.json',rows);log(f'{profile} {phase}: {len(rows)} configurations')
    if profile=='full':
        t,h=split();atomic(REPORT/'dataset_split.json',dict(tuning=t,confirmation=h,used_tuning=t[:6],used_confirmation=h[:24],warning='V2/V3 datasets/results were already inspected. V4 partition is tuning/confirmation, not an external blind validation.'))


def freeze():
    p=REPORT/'frozen_config.json'
    if p.exists():log(f'Existing frozen config retained: {p}');return json.loads(p.read_text())
    db=conn();states=db.execute("select state,count(*) from jobs where profile='full' and stage='TUNE' group by state").fetchall();log(f'Tuning states: {states}')
    if not states or any(s in ('pending','running') for s,_ in states):raise RuntimeError('Tuning incomplete')
    rows=[json.loads((RESULTS/f'{i}.json').read_text()) for (i,) in db.execute("select id from jobs where profile='full' and stage='TUNE' and state='done'")];df=pd.DataFrame(rows)
    if df.empty:raise RuntimeError('No tuning successes')
    expected=len(split()[0][:6])*2;df=df.dropna(subset=['spearman','jaccard_frac_0.2']);g=df.groupby(['budget_per_row','budget_policy']).agg(runs=('run_id','size'),jaccard=('jaccard_frac_0.2','mean'),rho=('spearman','mean'),bytes=('stored_graph_bytes','mean')).reset_index();g['coverage']=g.runs/expected;g['penalized_jaccard']=g.jaccard*g.coverage;g['penalized_rho']=g.rho*g.coverage-(1-g.coverage);g=g.sort_values(['budget_per_row','penalized_jaccard','penalized_rho','bytes'],ascending=[True,False,False,True]);g.to_csv(REPORT/'tuning_summary.csv',index=False);chosen={}
    for b in BUDGETS:
        h=g[(g.budget_per_row==b)&(g.coverage>=.8)]
        if h.empty:raise RuntimeError(f'No tuning policy with >=80% finite coverage at budget {b}')
        chosen[str(b)]=int(h.iloc[0].budget_policy)
    frozen=dict(policies=chosen,policy_definitions=POLICIES,validation_runs_per_candidate=expected,selection='penalized Jaccard, then penalized Spearman, then storage; >=80% finite coverage; fixed per budget before confirmation');atomic(p,frozen);log(f'FROZEN {frozen}');return frozen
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
    ds=c['dataset']; cfg=c.copy();cfg['stage']='E06' if c.get('scaling') else 'E09' if 'imbalance' in c else 'V4';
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
    mode=cfg['cert_mode'];n,d=x.shape;s=r['scores'];s2=r['bandwidth'];rows=[];arrays=[];start=time.perf_counter()
    if n*d>4_000_000:raise Skip('declared dense certificate workspace cap (4 million entries)')
    if mode=='probabilistic_cv':rows,arrays,valid=probabilistic_cv(x,s,s2,cfg,r.pop('_cert_Z'),r.pop('_cert_P'))
    elif mode=='probabilistic':rows,arrays,valid=probabilistic(x,s,s2,cfg)
    elif mode.startswith('hierarchical'):rows,arrays,valid=hierarchical(x,s,s2,cfg|{'cert_policy':mode.rsplit('_',1)[1]})
    else:
        _,_,valid=normalized(x)
        for f in cfg.get('cert_grid',[0.,.02,.1,.2]):
            v=legacy_certificate(x,s,s2,cfg|dict(cert_fraction=f,cert_m=64,bins=2,cert_pair_cap=cfg.get('cert_pair_cap',2000000)), 'cpu',None);lo=np.maximum(0,v['interval_lower']);hi=np.minimum(2,v['interval_upper']);bad=(lo>hi)|~np.isfinite(lo)|~np.isfinite(hi);lo[bad]=0;hi[bad]=2;lo[~valid]=np.nan;hi[~valid]=np.nan;rows.append(dict(cert_kind='legacy_v3',cert_policy='static_anchor',cert_fraction=f,cert_pair_budget=v['cert_pair_budget'],cert_pairs_evaluated=v['cert_pairs_evaluated'],cert_exact_fraction=v['cert_exact_fraction'],cert_runtime=v['cert_runtime'],cert_numeric_only=True));arrays.append((lo,hi))
    loarr=[];hiarr=[];members=[];excluded=[];discovered=[]
    for i,(row,(lo,hi)) in enumerate(zip(rows,arrays)):
        # Reference only enters post-hoc coverage / violation checks, never the bound construction.
        z=certificate_stats(lo,hi,valid,s,ref);members.append(z.pop('membership_top20'));excluded.append(z.pop('exclusion_top20'));discovered.append(z.pop('identified_set_top20'));row.update(z,checkpoint=i);loarr.append(lo);hiarr.append(hi)
    r.update(cert_history=rows,cert_lower=np.stack(loarr),cert_upper=np.stack(hiarr),cert_membership=np.stack(members),cert_exclusion=np.stack(excluded),cert_identified=np.stack(discovered),cert_runtime_total=time.perf_counter()-start)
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
        arrays={k:r.pop(k) for k in ['scores','initial_scores','cert_lower','cert_upper','cert_membership','cert_exclusion','cert_identified'] if k in r};p=ARR/f'{rid}.npz';tmp=p.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,p)
        for k in ['degree','variance','mean','energy','W','nearest_anchor','nearest_dist2']:r.pop(k,None)
        # Old V2 history contains score vectors; avoid huge redundant JSON.
        if isinstance(r.get('history'),list):r['history']=[{k:v for k,v in h.items() if k!='scores'} for h in r['history']]
        base.update(r,array_file=str(p.relative_to(OUT)),wall_total_seconds=time.perf_counter()-t)
    except Skip as e:base.update(status='skipped',reason=str(e))
    except Exception as e:base.update(status='failed',reason=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
    atomic(RESULTS/f'{rid}.json',base);return rid,base['status'],base.get('reason','')

def status(profile):
    db=conn();print('\n=== V4 STATUS',profile,'===',flush=True)
    for stage,state,count in db.execute('select stage,state,count(*) from jobs where profile=? group by stage,state order by stage,state',(profile,)):print(f'{stage:8} {state:9} {count:6}',flush=True)
    print('FAILURE / SKIP SUMMARY',flush=True)
    for count,err in db.execute("select count(*),error from jobs where profile=? and state in ('failed','skipped') group by error order by count(*) desc",(profile,)):print(f'{count:5} | {err}',flush=True)

def run(profile,phase,workers,device,stages=None):
    # Single coordinator per project; interruption leaves resumable running records.
    with (OUT/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);db=conn(); q='profile=?';args=[profile]
        if phase=='tune':q+=" and stage='TUNE'"
        elif phase=='confirm':q+=" and stage not in ('TUNE','V46')"
        elif phase=='scale':q+=" and stage='V46'"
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
    if dataset_weight and 'dataset' in f:
        a=f.groupby(['dataset']+keys,dropna=False)[cols].mean().reset_index();r=a.groupby(keys,dropna=False)[cols].mean();r['runs']=g.size();r['datasets']=a.groupby(keys,dropna=False).size()
    return r.reset_index()

def report(profile):
    R,D,H,C=collect(profile);folder=OUT/'STATS'/profile;fig=OUT/'FIGURES'/profile;folder.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    for name,f in [('runs',R),('downstream',D),('factor_history',H),('certificate_history',C)]:f.to_csv(folder/f'{name}.csv',index=False)
    if R.empty:log('No jobs registered');return
    r=R[R.status=='done'].copy();pd.crosstab(R.stage,R.status,margins=True).to_csv(folder/'status.csv');pd.crosstab(R.method,R.status,margins=True).to_csv(folder/'reliability.csv');R[R.status.isin(['failed','skipped'])].to_csv(folder/'failures_skips.csv',index=False)
    quality=['spearman','kendall','jaccard_frac_0.2','score_mae','relative_l2','runtime_method','stored_graph_bytes','peak_rss_bytes','peak_vram_bytes','common_features','valid_reference'];gain=['initial_spearman','delta_spearman','initial_jaccard','delta_jaccard','score_accepted','score_train_initial','score_train_final','score_validation_initial','score_validation_final','score_audit_initial','score_audit_final','kernel_error_initial','kernel_error_final']
    main=r[r.stage=='V41'];b=r[r.stage=='V43'].copy();scale=r[r.stage=='V46'].copy();rob=r[r.stage=='V45'].copy()
    if not b.empty:b['actual_bytes_per_row']=b.stored_graph_bytes/b.n_actual
    for fr in (b,scale):
        for col in ['stored_graph_bytes','peak_rss_bytes','peak_vram_bytes','candidate_buffer_bytes']:
            if col in fr:fr[col.replace('_bytes','_MiB')]=fr[col]/1048576
    tables={}
    tables['main_summary']=summary(main,['m','q','method'],quality,dataset_weight=True)
    tables['factor_gain']=summary(main[main.method.isin(['v4_score','v4_ungated'])],['m','q','method'],gain,dataset_weight=True)
    tables['budget_summary']=summary(b,['budget_per_row','method'],quality+['within_budget','actual_bytes_per_row','effective_m','effective_q','effective_k0'],dataset_weight=True)
    tables['scaling_summary']=summary(scale,['dataset','n_actual','device','method'],['runtime_method','stored_graph_MiB','peak_rss_MiB','peak_vram_MiB','candidate_buffer_MiB','peak_rss_increment_bytes'])
    ckeys=['cert_kind','cert_policy','n','cert_fraction','cert_diagnostic','cert_large'];ccols=['cert_exact_fraction','cert_unique_fraction','cert_coverage','cert_all_covered','cert_applicable','cert_mean_width','cert_top_0.1','cert_top_0.2','cert_top_0.5','identified_top_0.2','decision_fraction_0.2','membership_count_0.2','exclusion_count_0.2','cert_violation_0.2','identified_violation_0.2','membership_violation_0.2','cert_runtime']
    if not C.empty:
        if 'cert_diagnostic' not in C:C['cert_diagnostic']=False
        C['cert_diagnostic']=C.cert_diagnostic.map(lambda v:bool(v) if pd.notna(v) else False)
        if 'cert_large' not in C:C['cert_large']=False
        C['cert_large']=C.cert_large.map(lambda v:bool(v) if pd.notna(v) else False)
        tables['certificate_summary']=summary(C,ckeys,ccols)
        sums=[x for x in ['cert_top_0.2','identified_top_0.2','cert_violation_0.2','identified_violation_0.2','membership_violation_0.2'] if x in C];a=C.copy()
        for x in sums:a[x]=pd.to_numeric(a[x],errors='coerce')
        g=a.groupby(ckeys,dropna=False);v=g[sums].sum(min_count=1);v['runs']=g.size();tables['certificate_counts']=v.reset_index()
    if not D.empty:tables['downstream_summary']=summary(D,['stage','classifier','fraction','method'],['macro_f1','balanced_accuracy','minority_recall','nmi','ari','micro_f1','hamming_loss','cluster_accuracy'],dataset_weight=True)
    tables['robustness_summary']=summary(rob,['dataset','geometry','severity','d','noise','noise_level','imbalance','method'],quality+['clean_spearman','delta_spearman'])
    for name,tab in tables.items():tab.to_csv(folder/f'{name}.csv',index=False)
    tests=[]
    for (m,q),z in main.groupby(['m','q']):
        for metric in ['spearman','jaccard_frac_0.2','score_mae']:
            for row in paired(z,metric,['dataset','seed'],base='v4_score'):tests.append(row|dict(m=m,q=q))
    pd.DataFrame(tests).to_csv(folder/'paired_main.csv',index=False)
    bt=[]
    if not b.empty:
        for budget,z in b.groupby('budget_per_row'):
            for metric in ['spearman','jaccard_frac_0.2','score_mae','runtime_method']:
                for row in paired(z,metric,['dataset','seed'],base='v4_score'):bt.append(row|dict(budget_per_row=budget))
    pd.DataFrame(bt).to_csv(folder/'paired_budget.csv',index=False)
    dt=[]
    if not D.empty:
        for (stage,clf,frac),z in D.groupby(['stage','classifier','fraction']):
            for metric in ['macro_f1','balanced_accuracy','minority_recall','nmi','ari','micro_f1','hamming_loss']:
                for row in paired(z,metric,['dataset','seed']+(['imbalance'] if stage=='V45' and 'imbalance' in z else []),base='v4_score'):dt.append(row|dict(stage=stage,classifier=clf,fraction=frac))
    pd.DataFrame(dt).to_csv(folder/'paired_downstream.csv',index=False)
    fr=[]
    for (m,q),z in main.groupby(['m','q']):
        for metric in ['spearman','jaccard_frac_0.2']:
            if metric not in z:continue
            p=z.pivot_table(index=['dataset','seed'],columns='method',values=metric).dropna().groupby(level=0).mean()
            if len(p)>=3 and p.shape[1]>=3:
                a=friedmanchisquare(*[p[v] for v in p]);fr.append(dict(m=m,q=q,metric=metric,datasets=len(p),methods=p.shape[1],statistic=a.statistic,p=a.pvalue))
    pd.DataFrame(fr).to_csv(folder/'friedman.csv',index=False)
    # Compact publication figures, not hundreds of per-configuration plots.
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        plt.rcParams.update({'figure.facecolor':'#FAF8F2','axes.facecolor':'#FCF8F1','font.size':12,'axes.labelsize':13,'axes.titlesize':15,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42});cmap=plt.get_cmap('viridis')
        def save(f,name):f.tight_layout();f.savefig(fig/f'{name}.pdf',bbox_inches='tight');f.savefig(fig/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(f)
        def bar(tab,field,label,name):
            if tab.empty or field not in tab:return
            g=tab.groupby('method')[field].mean().dropna().sort_values()
            if g.empty:return
            f,a=plt.subplots(figsize=(8,4));a.barh(g.index,g,color=cmap(np.linspace(.15,.85,len(g))));a.set_xlabel(label);a.grid(axis='x',alpha=.15);save(f,name)
        for metric in ['spearman','jaccard_frac_0.2','score_mae']:bar(tables['main_summary'],metric,metric,'01_main_'+metric)
        if not b.empty:
            for metric in ['spearman','jaccard_frac_0.2','runtime_method','actual_bytes_per_row']:
                if metric not in b:continue
                f,a=plt.subplots(figsize=(7,4.2));g=tables['budget_summary']
                for i,(m,z) in enumerate(g.groupby('method')):a.plot(z.budget_per_row,z[metric],'o-',label=m,color=cmap(.15+.65*i/max(1,g.method.nunique()-1)))
                a.set(xscale='log',xlabel='Graph storage budget (bytes per row)',ylabel=metric);a.legend();save(f,'02_budget_'+metric)
        if not C.empty:
            g=tables['certificate_summary'];g=g[~g.cert_diagnostic & ~g.cert_large];g=g[g.n==g.n.max()]
            for metric in ['cert_top_0.2','identified_top_0.2','decision_fraction_0.2','cert_mean_width','cert_all_covered']:
                if metric not in g:continue
                f,a=plt.subplots(figsize=(7,4.2));
                for i,((kind,policy),z) in enumerate(g.groupby(['cert_kind','cert_policy'])):a.plot(z.cert_exact_fraction,z[metric],'o-',label=f'{kind}/{policy}',color=cmap(.12+.75*i/max(1,g.groupby(['cert_kind','cert_policy']).ngroups-1)))
                a.set(xlabel='Evaluated pair fraction (probabilistic: draws)',ylabel=metric);a.legend(fontsize=9);save(f,'03_cert_'+metric)
        if not scale.empty:
            for field in ['runtime_method','stored_graph_MiB','peak_rss_MiB','peak_vram_MiB']:
                if field not in scale:continue
                groups=list(scale.groupby('dataset'));nc=min(3,len(groups));nr=math_ceil(len(groups)/nc);f,axes=plt.subplots(nr,nc,figsize=(5*nc,3.8*nr),squeeze=False)
                for a,(ds,z) in zip(axes.ravel(),groups):
                    for i,(m,x) in enumerate(z.groupby('method')):
                        h=x.groupby('n_actual')[field].median().dropna();h=h[h>0];a.plot(h.index,h.values,'o-',label=m,color=cmap(.15+.65*i/max(1,z.method.nunique()-1)))
                    a.set(xscale='log',yscale='log',xlabel='Observations',ylabel=field,title=str(ds));a.legend(fontsize=8);a.grid(alpha=.12)
                for a in axes.ravel()[len(groups):]:a.set_visible(False)
                save(f,'04_scale_'+field)
        if not D.empty:
            for clf,z in D[(D.stage=='V44') & (D.fraction==.25)].groupby('classifier'):
                metric='nmi' if clf=='kmeans' else 'macro_f1';bar(z,metric,metric,'05_downstream_'+clf)
    except Exception as exc:log(f'FIGURE ERROR (CSV tables preserved): {exc}');traceback.print_exc()
    # Reproducibility snapshot, all outputs only V4.
    import importlib.metadata as md
    mods={}
    for name in ['numpy','scipy','scikit-learn','pandas','joblib','psutil','matplotlib','torch']:
        try:mods[name]=md.version(name)
        except md.PackageNotFoundError:mods[name]=None
    atomic(REPORT/f'environment_{profile}.json',dict(version=VERSION,python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),ram=psutil.virtual_memory().total,packages=mods,script_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},certificate='hierarchical real-arithmetic bounds, floating point guards; probabilistic simultaneous empirical Bernstein, not deterministic; separate diagnostic full-pair runs',evaluation='new seeds; V3-exposed tuning/confirmation partitions; exact reference only post-hoc except policy tuning',profiling='full method wall time synchronized; scale isolated fresh workers; storage excludes candidates, RSS/VRAM separate'))
    log(f'STATS {folder} ({len(r)} completed)');log(f'FIGURES {fig}')
    print(pd.crosstab(R.stage,R.status,margins=True).to_string())
    for name in ['main_summary','factor_gain','certificate_summary','certificate_counts','budget_summary']:
        if name in tables and not tables[name].empty:print('\n===',name,'===\n',tables[name].to_string(index=False,float_format=lambda x:f'{x:.5f}'))

def math_ceil(x):
    import math
    return math.ceil(x)

def cli():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['init','run','freeze','status','retry','report','plan']);p.add_argument('--profile',choices=['smoke','full'],default='full');p.add_argument('--phase',choices=['tune','confirm','scale','all'],default='all');p.add_argument('--workers',type=int,default=4);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--stages');a=p.parse_args()
    if a.command=='init':
        if a.profile=='smoke':initialize('smoke','all')
        elif a.phase=='tune':initialize('full','tune')
        else:initialize('full','confirm',json.loads((REPORT/'frozen_config.json').read_text()))
    elif a.command=='freeze':freeze()
    elif a.command=='run':run(a.profile,a.phase,max(1,a.workers),a.device,a.stages)
    elif a.command=='status':status(a.profile)
    elif a.command=='report':report(a.profile)
    elif a.command=='plan':
        from collections import Counter
        T=plan('full','tune');H=plan('full','confirm',{'policies':{str(b):0 for b in BUDGETS}});print(Counter(z['stage'] for z in T+H));print('TOTAL',len(T)+len(H),'tuning/confirmation selected',len(split()[0][:6]),len(split()[1][:24]));assert len({key(z) for z in T+H})==len(T+H)
    elif a.command=='retry':
        with (OUT/'runner.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);db=conn();db.execute("update jobs set state='pending',error=null where profile=? and state='failed'",(a.profile,));db.commit();status(a.profile)
if __name__=='__main__':cli()
CLFS_V4_EMBED_6_END
if [[ -f "$SRC/clfs_v4.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/clfs_v4.py"; then echo "[ERROR] Existing source differs: $SRC/clfs_v4.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/clfs_v4.py"; fi
TMP="$SRC/.selftest_v4.py.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_7_END'
"""CPU arithmetic, gradient and independent interval tests; optional actual CUDA path."""
import argparse
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.optimize import check_grad
from core_v4 import score_and_gradient,features_stats,run_rank
from cert_v4 import hierarchical,probabilistic,probabilistic_cv,certificate_stats,normalized
from core_v3 import exact,sigma2
from plan_v4 import BASE,budget,POLICIES,BUDGETS

def test(device='cpu'):
    rng=np.random.default_rng(42);X=rng.normal(size=(90,9));X[:,0]=X[:,1]*.6+rng.normal(scale=.02,size=90);s2=sigma2(X,77);Z=sp.csr_matrix(rng.uniform(.05,1,(90,12)));P=rng.uniform(.05,.5,(12,5));stats=features_stats(Z,X);target=rng.uniform(.5,1.3,9)
    f=lambda p:score_and_gradient(p.reshape(P.shape),stats,target)[0];g=lambda p:score_and_gradient(p.reshape(P.shape),stats,target)[1].ravel();err=check_grad(f,g,P.ravel());assert err<1e-5,err
    W=(Z@P)@(Z@P).T;degree=W.sum(1);mu=degree@X/degree.sum();r=.5*(W[:,:,None]*(X[:,None]-X[None,:])**2).sum((0,1))/(degree@(X-mu)**2);np.testing.assert_allclose(score_and_gradient(P,stats),r,rtol=1e-9,atol=1e-10)
    ref=exact(X,s2,device)['scores'];c=BASE|dict(seed=77,cert_grid=[0.,.05,.2,1.],cert_blocks=2048,cert_leaf=5,cert_pair_cap=100000,prob_grid=[.02,.1,.2],prob_pair_cap=3000);rows,intervals,valid=hierarchical(X,ref,s2,c)
    for row,(lo,hi) in zip(rows,intervals):
        assert row['cert_pairs_evaluated']<=row['cert_pair_budget'];assert np.all(ref>=lo-1e-7) and np.all(ref<=hi+1e-7),(lo,ref,hi);a=certificate_stats(lo,hi,valid,ref,ref);assert a['cert_all_covered'] and not a['cert_violation_0.2'] and not a['membership_violation_0.2']
    assert rows[-1]['cert_pairs_evaluated']==len(X)*(len(X)-1);assert np.max(intervals[-1][1]-intervals[-1][0])<1e-5
    # Verify disjoint exact blocks and score-scale invariance on nontrivial transformations.
    Y=X.copy();Y[:,0]*=1e-3;Y[:,2]+=123;s3=sigma2(Y,78);ref2=exact(Y,s3,device)['scores'];_,iv,_=hierarchical(Y,ref2,s3,c);assert np.all(iv[-1][0]<=ref2+1e-7) and np.all(iv[-1][1]>=ref2-1e-7)
    p,ints,v=probabilistic(X,ref,s2,c);assert all(z['cert_pairs_evaluated']<=z['cert_pair_budget'] for z in p);assert all(np.all(l<=u) for l,u in ints)
    p,ints,v=probabilistic_cv(X,ref,s2,c,Z,P);assert all(z['cert_pairs_evaluated']<=z['cert_pair_budget'] for z in p);assert all(np.all(l<=u) for l,u in ints)
    for mode in ['v4_score','v4_ungated']:
        for A,dev in [(X,device),(sp.csr_matrix(X),'cpu')]:
            c=BASE|dict(method=mode,seed=77,m=16,q=6,k0=4,kmax=4,nmf_steps=8,score_steps=4,score_pairs=1000);r=run_rank(A,c,dev);assert np.all(r['degree']>0) and np.isfinite(r['scores']).all();assert r['score_validation_final']<=r['score_validation_initial']+1e-12 if mode=='v4_score' else True
    for n in (90,1500,10000):
        for b in BUDGETS:
            for i in range(len(POLICIES)):
                c=budget(dict(method='v4_score',budget_per_row=b,budget_policy=i),n);assert 12*n*c['k0']+4*(n+1)+8*c['m']*c['q']<=b*n
    print(f'PASS {device}: gradient={err:.3g}; exact moments, hierarchical coverage/full-pair audit, confidence interval shape, sparse/dense positive factors and all budget policies')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args();test('cpu')
    if a.device!='cpu':
        try:import torch
        except ImportError:torch=None
        if torch is not None and torch.cuda.is_available():test('cuda')
        elif a.device=='cuda':raise RuntimeError('CUDA requested but unavailable')
CLFS_V4_EMBED_7_END
if [[ -f "$SRC/selftest_v4.py" ]]; then
  if ! cmp -s "$TMP" "$SRC/selftest_v4.py"; then echo "[ERROR] Existing source differs: $SRC/selftest_v4.py" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/selftest_v4.py"; fi
TMP="$SRC/.README.md.install.$$"
cat > "$TMP" <<'CLFS_V4_EMBED_8_END'
# CLFS V4 — targeted feature-score and certification study

A self-contained extension of CLFS V2/V3, using the existing local datasets and Python environment. No network downloads or dependency installation. V2 and V3 are read-only; outputs are under `CLFS_ROOT/V4`. Default root: `/home/tahiti/CLFS_Revision`.

## Run
Place CLFS_V4_ALL.sh anywhere on the server:
```bash
cd /home/tahiti/CLFS_Revision
bash /path/to/CLFS_V4_ALL.sh plan
bash /path/to/CLFS_V4_ALL.sh all 4 auto
```
Other commands: smoke, tune, confirm, scale, resume, status, report, retry, retry-smoke. Optional arguments are worker count and backend (auto, cpu, cuda). Set CLFS_PYTHON to an existing Python executable to override the default. CLFS_THREADS controls BLAS threads per worker (default 2). Dense distance operations may use CUDA; sparse input and other operations use CPU. For GPU memory pressure start with fewer workers or CPU. Scaling is serialized in fresh processes. Logs are live and retained; no nohup/tmux. Do not run multiple coordinators concurrently.

The standalone script embeds all Python sources and installs them without replacing different source files. Alternatively, unpack the source ZIP and run the same launcher. The source requires Python 3.11+ for fresh scaling workers, NumPy, SciPy, scikit-learn, pandas, matplotlib, joblib, psutil; PyTorch is optional for CPU. For the existing server environment, no install is intended.

## Method
V4-score keeps the nonnegative factor graph W_tilde = Z P P^T Z^T, with sparse nonnegative assignments Z and P >= 0. The score is evaluated exactly on the represented graph using sufficient statistics. With fixed assignments, the nonnegative factor is optimized using analytic gradients of a feature-score discrepancy objective against an independent sampled-pair estimate of the target Laplacian Score. The feature subset includes top-boundary features and other sampled valid features. Kernel and factor regularization limit drift. Training, validation, and audit pair streams are independent. The gate chooses among optimization checkpoints using validation estimates; the ungated control uses the final training iterate. No dense exact feature ranking is used for optimization or gate decisions. Exact rankings are used for post-hoc evaluation and tuning the budget policy on the tuning partition only. An independent audit proxy is not a certificate and does not guarantee improvement in the exact score.

The deterministic hierarchy uses disjoint rectangular blocks over ordered pairs, Gaussian affinity bounds from distances/radii/boxes, exact diagonal contributions, and interval arithmetic on weighted moments to enclose scores. It prioritizes either geometric uncertainty or uncertainty relevant to the candidate top-k boundary. Point-pair evaluation is progressively expanded within declared work caps. Top-k certification requires disjoint score intervals; individual membership and exclusion are also reported. The arithmetic proof is in real arithmetic; implementation uses guarded float64, not a directed-rounding validated-numerics package.

The probabilistic alternatives use iid ordered off-diagonal pair samples with replacement, exact diagonal contributions, simultaneous empirical Bernstein intervals over the feature moments and budget checkpoints, with family error probability 0.05 per run. The control-variate option uses residuals relative to a fixed bounded nonnegative low-rank graph, whose moment contributions are computed exactly in the representation; it uses separate certification samples. Neither probabilistic alternative is a deterministic guarantee. No simultaneous 95% coverage across all independent experimental runs is asserted. Overlapping intervals yield abstention. Full-pair diagnostics are separately identified and are not scalability evidence.

## Frozen study plan (72 local OpenML datasets available)
| Stage | Runs | Purpose |
| --- | ---: | --- |
| TUNE | 192 | Six tuning datasets, two seeds, four storage budgets, four joint allocation policies |
| V41 | 480 | 24 confirmation datasets, two seeds, two landmark/rank configurations, five methods |
| V42 | 264 | Static, hierarchical, and probabilistic certificate experiments; diagnostic and 10k/50k stress cases |
| V43 | 288 | Matched upper storage budgets of 64, 128, 256, 512 bytes/sample |
| V44 | 174 | Clustering and held-out classification, simple feature baselines, sparse RCV1 |
| V45 | 90 | Outliers, feature dimension, noise, imbalance |
| V46 | 144 | Isolated scaling time/RSS/VRAM, 2.5k, 10k, available full data (synthetic 250k) |
| Total | 1632 | Plus 20 smoke checks |

The V3 hash-based split is retained, with a limited subset and new V4 seeds. All these datasets were previously exposed during V2/V3 development; confirmation is not external blind testing. The storage budget is a bound on the represented graph, not on all temporary/workspace allocations. Actual bytes and peak RAM/VRAM are reported separately. Nyström does not have a sparse assignment parameter, and full-rank V3 does not have the same rank limit as the low-rank methods; compare these controls as such. Score errors for Nyström failures are not fabricated; all failures and declared skips are retained. The plan size depends on actual local dataset availability; declared sample-size/work caps may produce skips. Tuning freezes the jointly selected allocation by the predeclared rule before confirmation. If fewer than 80% of tuning configurations yield finite results for every eligible budget policy, the affected budget policy cannot be selected automatically and the pipeline stops rather than using test results.

## Outputs
- V4/queue.sqlite, results/*.json, arrays/*.npz: job states, configurations, metrics, and feature-level values/intervals.
- V4/reports/: frozen allocation, tuning summary, plans, dataset split, environment and source hashes.
- V4/STATS/full/: raw table, failure and skip table, main results, factor gains/history, certificate history/counts/summary, storage comparisons, downstream metrics, robustness, scaling, Wilcoxon/Holm paired comparisons with dataset-level bootstrap intervals, Friedman tests.
- V4/FIGURES/full/: PDF/PNG figures; V4/logs/: execution logs.
- smoke versions under STATS/smoke and FIGURES/smoke.
No claim of a numerical improvement or nonzero certification rate is made before the full study has executed.

## Source
clfs_v4.py (queue, execution, evaluation, reports); core_v4.py (score-aware optimization); cert_v4.py (hierarchical and probabilistic intervals); plan_v4.py (fixed design); selftest_v4.py (gradient, interval, sparse, budget checks); core_v3.py, v2_core_snapshot.py, data_v3.py (embedded compatible prior methods, data readers).
CLFS_V4_EMBED_8_END
if [[ -f "$SRC/README.md" ]]; then
  if ! cmp -s "$TMP" "$SRC/README.md"; then echo "[ERROR] Existing source differs: $SRC/README.md" >&2; rm -f "$TMP"; exit 2; fi
  rm -f "$TMP"
else mv "$TMP" "$SRC/README.md"; fi
# Source files are embedded above; the existing V2 directory is never used for writes.
export CLFS_ROOT="$ROOT" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CLFS_THREADS:-2}" MKL_NUM_THREADS="${CLFS_THREADS:-2}" OPENBLAS_NUM_THREADS="${CLFS_THREADS:-2}" NUMEXPR_NUM_THREADS="${CLFS_THREADS:-2}"
cd "$ROOT"; mkdir -p V4/logs
B="$SRC/clfs_v4.py"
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
  "$PY" -u "$SRC/selftest_v4.py" --device "$DEVICE" 2>&1 | tee V4/logs/selftest.log
  invoke init --profile smoke
  invoke run --profile smoke --workers 2 --device "$DEVICE" 2>&1 | tee -a V4/logs/smoke.log
  "$PY" - "$ROOT" <<'PY'
import sqlite3,sys
from pathlib import Path
D=sqlite3.connect(Path(sys.argv[1])/'V4/queue.sqlite');r=D.execute("select state,count(*) from jobs where profile='smoke' group by state").fetchall();print('[SMOKE]',r)
if not r or any(s!='done' for s,n in r):raise SystemExit('Smoke gate failed; full study not started. Inspect V4/logs/smoke.log; retry-smoke will requeue only failures.')
PY
  invoke report --profile smoke 2>&1 | tee -a V4/logs/smoke_report.log
}
tune(){
  invoke init --profile full --phase tune
  invoke run --profile full --phase tune --workers "$WORKERS" --device "$DEVICE" 2>&1 | tee -a V4/logs/tune.log
  invoke freeze --profile full
}
confirm(){
  invoke init --profile full --phase confirm
  invoke run --profile full --phase confirm --workers "$WORKERS" --device "$DEVICE" 2>&1 | tee -a V4/logs/confirm.log
}
scale(){
  invoke init --profile full --phase confirm
  invoke run --profile full --phase scale --workers 1 --device "$DEVICE" 2>&1 | tee -a V4/logs/scale.log
}
report(){ invoke report --profile full 2>&1 | tee -a V4/logs/report.log; }
case "$MODE" in
  all) smoke; tune; confirm; scale; report ;;
  resume|run) tune; confirm; scale; report ;;
  smoke) smoke ;;
  retry-smoke) invoke retry --profile smoke; smoke ;;
  plan) invoke plan --profile full ;;
  tune) tune ;;
  confirm) confirm ;;
  scale) scale; report ;;
  status) invoke status --profile full ;;
  report|stats) report ;;
  retry) invoke retry --profile full; tune; confirm; scale; report ;;
  *) echo "Usage: $0 all|resume|smoke|retry-smoke|plan|tune|confirm|scale|status|report|retry [workers] [auto|cpu|cuda]" >&2; exit 2 ;;
esac
