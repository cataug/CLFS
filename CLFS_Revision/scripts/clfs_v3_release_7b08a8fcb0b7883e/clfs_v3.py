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
