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
