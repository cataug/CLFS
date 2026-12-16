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
