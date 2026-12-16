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
