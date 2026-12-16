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
