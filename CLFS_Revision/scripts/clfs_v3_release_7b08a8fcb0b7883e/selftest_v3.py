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
