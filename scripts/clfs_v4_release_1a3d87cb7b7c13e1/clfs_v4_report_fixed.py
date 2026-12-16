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
                    positive = any(
                        len(line.get_ydata()) and
                        np.any(np.asarray(line.get_ydata()) > 0)
                        for line in a.lines
                    )
                    if positive:
                        a.set(
                            xscale='log', yscale='log',
                            xlabel='Observations',
                            ylabel=field, title=str(ds)
                        )
                        a.legend(fontsize=8)
                        a.grid(alpha=.12)
                    else:
                        a.set_title(str(ds))
                        a.text(
                            .5, .5, 'No positive measurements',
                            ha='center', va='center',
                            transform=a.transAxes
                        )
                        a.set_xticks([])
                        a.set_yticks([])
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
