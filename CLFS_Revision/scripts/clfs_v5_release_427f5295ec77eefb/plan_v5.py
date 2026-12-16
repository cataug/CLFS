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
