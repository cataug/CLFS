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
