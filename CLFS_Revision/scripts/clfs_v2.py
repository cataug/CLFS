#!/usr/bin/env python3
"""CLFS revision benchmark V2, standalone runner for the previously downloaded datasets."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(k,'2')
import sys,json,time,hashlib,sqlite3,argparse,traceback,threading,fcntl,platform,subprocess,re,csv,shlex,itertools
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import arff
from scipy.stats import friedmanchisquare,wilcoxon,rankdata
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification,make_blobs,make_moons
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,normalized_mutual_info_score,adjusted_rand_score
import joblib,psutil
from clfs_v2_core import graph_rank,metrics,sets,verified_subspace,bound_report,DELTA,sigma2

ROOT=Path(os.environ.get('CLFS_ROOT','/home/tahiti/CLFS_Revision')); DATA=ROOT/'datasets'; V=ROOT/'V2'; DB=V/'queue.sqlite'; RAW=V/'raw_cache'; CACHE=V/'rank_cache'; GRAPH=V/'graph_cache'; RES=V/'results'; STATS=V/'STATS'; FIG=V/'FIGURES'; REPORT=V/'reports'; VERSION='CLFS-V2.0.0'
for p in (V,RAW,CACHE,GRAPH,RES,STATS,FIG,REPORT): p.mkdir(parents=True,exist_ok=True)
METHODS=['exact_dense','exact_block','nystrom','anchor','knn','self_tuned_knn','clfs_fixed','clfs_uniform','clfs_random','clfs','clfs_nonnegative','bipartite_adapt','rep_knn_adapt','structural_adapt','gravity_adapt','dispersion_adapt']
ADAPT=['bipartite_adapt','rep_knn_adapt','structural_adapt','gravity_adapt','dispersion_adapt']
# Pre-specified reproducible representative subset; missing IDs are replaced in sorted order.
PREFERRED=['3','31','44','300','554','1468','1478','1485','1590','4134','40978','40996']
LARGE=['554','40996','40923','40927','23517','covertype','rcv1']

def log(s): print(time.strftime('[%H:%M:%S]'),s,flush=True)
def sanitize(o):
    if isinstance(o,dict): return {str(k):sanitize(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [sanitize(v) for v in o]
    if isinstance(o,np.ndarray): return sanitize(o.tolist())
    if isinstance(o,np.generic): return sanitize(o.item())
    if isinstance(o,float) and not np.isfinite(o): return None
    return o

def atomic(path,o):
    path.parent.mkdir(parents=True,exist_ok=True); t=path.with_name(path.name+f'.{os.getpid()}.tmp'); t.write_text(json.dumps(sanitize(o),allow_nan=False,indent=2)); os.replace(t,path)
def ident(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]
def connect():
    db=sqlite3.connect(DB,timeout=60); db.execute('PRAGMA journal_mode=WAL'); db.execute('CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,stage TEXT,cfg TEXT,state TEXT,error TEXT,started REAL,finished REAL)'); db.commit(); return db

def manifest(): return json.loads((ROOT/'reports/dataset_manifest.json').read_text())
def ds_ids(): return sorted([str(i) for i in manifest()['resolved_cc18_data_ids']],key=int)

def mk(stage,ds,method,seed,**kw): return dict(version=VERSION,stage=stage,dataset=str(ds),method=method,seed=seed,n=2500,landmarks=256,rank=64,k0=8,kmax=20,strategy='minibatch',bandwidth_multiplier=1.,tolerance=.005,**{})|kw

def plan(profile):
    ids=ds_ids(); subset=list(dict.fromkeys([x for x in PREFERRED if x in ids]+ids))[:12]; large=[x for x in LARGE if x in ids or x in ('rcv1','covertype')]; A=[]
    if profile=='smoke':
        # All algorithms, all coverage policies, both reference paths, every experimental block.
        for meth in METHODS: A.append(mk('E01','synthetic',meth,0,n=120,d=24))
        for st in ('random','lloyd_random','lloyd_plus','kmeans++','farthest','probcover_adapt','fermat_cover_adapt'): A.append(mk('E02','synthetic','clfs',0,n=120,d=24,strategy=st,landmarks=24,rank=8))
        for meth in ('anchor','anchor_adaptive','clfs_fixed','clfs','clfs_uniform','clfs_nonnegative'): A.append(mk('E03','synthetic',meth,0,n=120,d=24,landmarks=32,rank=8))
        for meth in ('anchor','nystrom','clfs_fixed','clfs_nonnegative','clfs'): A.append(mk('E04','synthetic',meth,0,n=100,d=16,landmarks=24,rank=8,certificate=True))
        for meth in ('all','random','variance','fisher','exact_block','clfs'): A.append(mk('E05','synthetic',meth,0,n=140,d=20,downstream=True,landmarks=32,rank=8))
        for stage,kw in [('E06',dict(n=160)),('E07',dict(n=100,d=64)),('E08',dict(n=120,noise='irrelevant',noise_level=.3)),('E09',dict(n=200,d=20,imbalance=5,downstream=True)),('E10',dict(n=100,geometry='moons',severity=.5)),('E11',dict(n=120,parameter='rank',parameter_value=8,rank=8)),('E12',dict(n=120,tolerance=-1.,refinement='sensitivity'))]: A.append(mk(stage,'synthetic','clfs',0,**kw))
        for ds in ('31','44'):
            if (DATA/'openml'/ds/'data.arff').exists():
                A.append(mk('E01',ds,'clfs',0,n=200,landmarks=32,rank=8));A.append(mk('E05',ds,'clfs',0,n=200,landmarks=32,rank=8,downstream=True))
        if (DATA/'openml/554/data.arff').exists():A.append(mk('E06','554','clfs',0,n=500,landmarks=32,rank=8))
        if (DATA/'large/rcv1/X.npz').exists():A.append(mk('E06','rcv1','clfs',0,n=200,landmarks=24,rank=8))
        return A
    for ds,m,s in itertools.product(ids,METHODS,range(10)): A.append(mk('E01',ds,m,s))
    for ds,st,s in itertools.product(subset,['random','lloyd_random','lloyd_plus','kmeans++','farthest','probcover_adapt','fermat_cover_adapt'],range(10)): A.append(mk('E02',ds,'clfs',s,strategy=st))
    for ds,m,s in itertools.product(subset,['anchor','anchor_adaptive','clfs_fixed','clfs_random','clfs_uniform','clfs_global','clfs_nonnegative','clfs'],range(10)): A.append(mk('E03',ds,m,s))
    for ds,n,m,s in itertools.product(subset[:6],[500,1000,2500],['anchor','nystrom','clfs_fixed','clfs','clfs_nonnegative'],range(5)): A.append(mk('E04',ds,m,s,n=n,certificate=True))
    for ds,m,s in itertools.product(ids,['all','random','variance','fisher','exact_block','nystrom','anchor','clfs','bipartite_adapt'],range(5)): A.append(mk('E05',ds,m,s,downstream=True))
    for m,s in itertools.product(['all','variance','anchor','nystrom','clfs'],range(3)):
        A.append(mk('E05','rcv1',m,s,n=10000,downstream=True,rcv1_multilabel=True))
    for ds,n,m,s in itertools.product(large+['synthetic'],[500,1000,2500,5000,10000,25000,50000,100000,250000,500000,0],['exact_dense','exact_block','nystrom','anchor','clfs','clfs_nonnegative','bipartite_adapt'],range(3)):
        if ds=='synthetic' and n==0: continue
        A.append(mk('E06',ds,m,s,n=n,scaling=True,d=64))
    for g,d,m,s in itertools.product(['classification','blobs'],[16,64,256,512,1024,4096],['exact_block','nystrom','anchor','clfs'],range(3)): A.append(mk('E07','synthetic',m,s,n=2500,d=d,geometry=g))
    for ds,ns,l,m,s in itertools.product(subset[:8],['gaussian','irrelevant'],[0.,.1,.3,.5],['exact_block','nystrom','anchor','clfs'],range(5)): A.append(mk('E08',ds,m,s,noise=ns,noise_level=l))
    # Real binary imbalance is created by reducing one class, without replacement; synthetic ratios are separate.
    for ds,ratio,m,s in itertools.product(['synthetic']+subset[:8],[1,5,10,50],['exact_block','nystrom','anchor','clfs'],range(5)): A.append(mk('E09',ds,m,s,imbalance=ratio,downstream=True,d=64))
    for m,s in itertools.product(['exact_block','nystrom','anchor','clfs'],range(5)): A.append(mk('E09','covertype',m,s,n=10000,downstream=True))
    for g,l,m,s in itertools.product(['density','moons','anisotropic','outliers'],[0.,.25,.5,1.],['exact_block','anchor','clfs'],range(5)): A.append(mk('E10','synthetic',m,s,d=64,geometry=g,severity=l))
    for ds,s in itertools.product(subset,range(5)):
        for par,vs in {'landmarks':[64,128,256,512],'rank':[16,32,64,128],'k0':[4,8,12,16],'kmax':[12,20,32,48],'bandwidth_multiplier':[.25,.5,1.,2.],'tolerance':[.001,.005,.01,.05]}.items():
            for val in vs: A.append(mk('E11',ds,'clfs',s,parameter=par,parameter_value=val,**{par:val}))
    for ds,m,q,s in itertools.product(subset[:6],[64,128,256,512],[16,32,64,128],range(5)):
        if q<=m: A.append(mk('E11',ds,'clfs',s,landmarks=m,rank=q,parameter='joint_m_q',parameter_value=f'{m}/{q}'))
    for ds,pol,s in itertools.product(subset,['random','distance','residual','sensitivity'],range(5)): A.append(mk('E12',ds,'clfs',s,refinement=pol,tolerance=-1.))
    return A

def init(profile):
    items=plan(profile); db=connect()
    for it in items:
        it['profile']=profile; db.execute('INSERT OR IGNORE INTO jobs(id,stage,cfg,state) VALUES(?,?,?,?)',(ident(it),it['stage'],json.dumps(it,sort_keys=True),'pending'))
    db.commit(); atomic(REPORT/f'plan_{profile}.json',items); log(f'{profile}: {len(items)} configurations'); status(profile)

# Data readers: fast local cache, preserving metadata and avoiding data duplication on every job.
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
    if path.exists(): return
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
    return joblib.load(RAW/f'{ds}.joblib',mmap_mode='r')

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

def noise(x,c):
    l=c.get('noise_level',0.); mode=c.get('noise'); rng=np.random.default_rng(c['seed']+719)
    if not l or not mode: return x
    if sp.issparse(x):
        if x.shape[0]*x.shape[1]>20_000_000: raise ValueError('Dense noise budget exceeded')
        x=x.toarray()
    if mode=='gaussian': return x+rng.normal(scale=l,size=x.shape)
    return np.column_stack([x,rng.normal(size=(x.shape[0],max(1,int(x.shape[1]*l))))])

def variance(x):
    if sp.issparse(x): return np.asarray(x.multiply(x).mean(0)).ravel()-np.asarray(x.mean(0)).ravel()**2
    return np.var(x,axis=0)

def ranking(x,c,device,y=None,cache=True):
    m=c['method']; t=time.perf_counter()
    if m in ('all','random','variance','fisher'):
        if m=='all': s=np.arange(x.shape[1],dtype=float)
        elif m=='random': s=np.random.default_rng(c['seed']).random(x.shape[1])
        elif m=='variance': s=-variance(x)
        else:
            mu=np.asarray(x.mean(0)).ravel(); a=np.zeros(x.shape[1]); b=a.copy()
            for lab in np.unique(y):
                z=x[y==lab]; mm=np.asarray(z.mean(0)).ravel(); a+=z.shape[0]*(mm-mu)**2; b+=z.shape[0]*variance(z)
            s=-a/(b+DELTA)
        return dict(scores=s,runtime=time.perf_counter()-t,history=[],cache_hit=False)
    # Hash actual transformed data; references and identical configurations are reusable.
    h=hashlib.sha256(); h.update(str(x.shape).encode())
    if sp.issparse(x):
        for arr in (x.data,x.indices,x.indptr): h.update(memoryview(np.ascontiguousarray(arr)).cast('B'))
    else: h.update(memoryview(np.ascontiguousarray(x)).cast('B'))
    cfg={k:c[k] for k in ('method','seed','landmarks','rank','k0','kmax','strategy','bandwidth_multiplier','tolerance','refinement') if k in c}
    if m in ('exact','exact_block','exact_dense','knn','self_tuned_knn'): cfg={k:v for k,v in cfg.items() if k in ('method','seed','bandwidth_multiplier') or (k=='k0' and m in ('knn','self_tuned_knn'))}
    cert=bool(c.get('certificate')); key=ident({'version':VERSION,'x':h.hexdigest(),'cfg':cfg,'device':device,'cert':cert}); p=CACHE/f'{key}.joblib'; lock=CACHE/f'{key}.lock'
    # Lock prevents duplicate expensive reference calculations across workers.
    with lock.open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if cache and p.exists():
            r=joblib.load(p); r['cache_hit']=True; return r
        with Monitor() as mon:
            if device=='cuda':
                import torch
                torch.cuda.reset_peak_memory_stats()
            extra={'_data_hash':h.hexdigest(),'_graph_cache':str(GRAPH)} if c['stage']!='E06' else {}
            r=graph_rank(x,c|extra,device,cert)
            if device=='cuda':
                torch.cuda.synchronize();r['method_peak_vram_bytes']=int(torch.cuda.max_memory_allocated())
        r['method_peak_rss_bytes']=mon.peak; r['method_peak_rss_increment_bytes']=max(0,mon.peak-mon.baseline);r['cache_hit']=False
        if cache:
            tmp=p.with_name(p.name+f'.{os.getpid()}.tmp'); joblib.dump(r,tmp,compress=3); os.replace(tmp,p)
        return r

def landmark_coverage(r,y):
    if 'nearest_anchor' not in r or sp.issparse(y):return []
    yy=np.asarray(y).ravel(); ix=r['nearest_anchor']; ds=r['nearest_dist2']; out=[]
    for lab in np.unique(yy):
        mask=yy==lab; out.append(dict(label=str(lab),n=int(mask.sum()),mean_nearest_distance=float(np.sqrt(ds[mask]).mean()),q90_nearest_distance=float(np.quantile(np.sqrt(ds[mask]),.9)),distinct_nearest_landmarks=int(np.unique(ix[mask]).size)))
    return out

def downstream(x,y,c,device):
    if sp.issparse(y): raise ValueError('Multilabel RCV1 downstream outside single-label CC18 protocol')
    y=np.asarray(y).ravel(); lab,cnt=np.unique(y,return_counts=True); keep=np.isin(y,lab[cnt>=2]); x=take(x,np.flatnonzero(keep)); y=y[keep]; n=len(y); nc=len(np.unique(y)); testn=max(nc,int(np.ceil(.25*n)))
    if nc<2 or n-testn<nc: raise ValueError('Not enough observations for stratified holdout')
    rng=np.random.default_rng(c['seed']); tr=[];te=[]
    for lab in np.unique(y):
        ix=rng.permutation(np.flatnonzero(y==lab)); k=min(len(ix)-1,max(1,int(round(len(ix)*.25))));te.extend(ix[:k]);tr.extend(ix[k:])
    tr=rng.permutation(tr);te=rng.permutation(te); A,B=preprocess(take(x,tr),take(x,te)); rankX=preprocess(take(x,tr),scale=False)[0] if c['method']=='variance' else A; r=ranking(rankX,c,device,y[tr]); s=r['scores']; out=[]; lbl,ct=np.unique(y[tr],return_counts=True); minority=lbl[ct.argmin()]; fractions=[1.] if c['method']=='all' else [.1,.25,.5,.75]
    for f in fractions:
        k=max(1,int(A.shape[1]*f)); ix=sets(s,k)
        if not len(ix): continue
        AT=A[:,ix]; BT=B[:,ix]
        for name,model in [('logistic',LogisticRegression(max_iter=1000,random_state=c['seed'])),('random_forest',RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=c['seed'])),('knn5',KNeighborsClassifier(n_neighbors=min(5,len(tr)),n_jobs=1))]:
            t=time.perf_counter(); model.fit(AT,y[tr]); p=model.predict(BT); mask=y[te]==minority; out.append(dict(classifier=name,fraction=f,selected=len(ix),accuracy=accuracy_score(y[te],p),macro_f1=f1_score(y[te],p,average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y[te],p),minority_recall=float(np.mean(p[mask]==minority)) if mask.any() else None,runtime=time.perf_counter()-t))
        t=time.perf_counter(); km=KMeans(n_clusters=nc,n_init=10,random_state=c['seed']).fit(AT); p=km.predict(BT); _,a=np.unique(y[te],return_inverse=True); _,b=np.unique(p,return_inverse=True); mat=np.zeros((a.max()+1,b.max()+1),int); np.add.at(mat,(a,b),1); i,j=linear_sum_assignment(-mat); out.append(dict(classifier='kmeans',fraction=f,selected=len(ix),cluster_accuracy=float(mat[i,j].sum()/len(te)),nmi=normalized_mutual_info_score(y[te],p),ari=adjusted_rand_score(y[te],p),runtime=time.perf_counter()-t))
    result=dict(n_train=len(tr),n_test=len(te),n_features=A.shape[1],downstream=out,runtime_method=r['runtime'],cache_hit=r['cache_hit'],classes={str(a):int(b) for a,b in zip(*np.unique(y,return_counts=True))})
    if c['stage']=='E09': result['landmark_coverage']=landmark_coverage(r,y[tr])
    if c['stage']=='E09' and c['method'] not in ('all','random','variance','fisher') and A.shape[0]<=7500:
        ref=ranking(A,c|{'method':'exact_block','certificate':False},device); result.update(metrics(ref['scores'],s))
    return result

def rcv1_downstream(c,device):
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.metrics import hamming_loss
    x,y=real('rcv1'); rng=np.random.default_rng(c['seed']); limit=c['n'] or 10000; tr=rng.choice(23149,min(limit,23149),False); te=rng.choice(np.arange(23149,x.shape[0]),min(limit,x.shape[0]-23149),False); A,B=preprocess(x[tr],x[te]); Y=y[tr].tocsr(); Yt=y[te].tocsr(); good=np.flatnonzero((np.asarray(Y.sum(0)).ravel()>0)&(np.asarray(Y.sum(0)).ravel()<Y.shape[0]));Y=Y[:,good];Yt=Yt[:,good]
    r=ranking(A,c,'cpu');out=[]
    for f in ([1.] if c['method']=='all' else [.1,.25,.5,.75]):
        ix=sets(r['scores'],max(1,int(A.shape[1]*f)));t=time.perf_counter();model=OneVsRestClassifier(LogisticRegression(max_iter=300,solver='liblinear',random_state=c['seed']),n_jobs=1);model.fit(A[:,ix],Y);pred=model.predict(B[:,ix]);out.append(dict(classifier='ovr_logistic_multilabel',fraction=f,selected=len(ix),macro_f1=f1_score(Yt,pred,average='macro',zero_division=0),micro_f1=f1_score(Yt,pred,average='micro',zero_division=0),hamming_loss=hamming_loss(Yt,pred),runtime=time.perf_counter()-t))
    return dict(n_train=len(tr),n_test=len(te),n_features=A.shape[1],n_labels_evaluated=len(good),downstream=out,runtime_method=r['runtime'],cache_hit=r['cache_hit'],protocol='RCV1_chronological_multilabel')

class Monitor:
    def __init__(self): self.stop=threading.Event(); self.proc=psutil.Process(); self.peak=self.proc.memory_info().rss; self.baseline=self.peak
    def loop(self):
        while not self.stop.wait(.025): self.peak=max(self.peak,self.proc.memory_info().rss)
    def __enter__(self): self.th=threading.Thread(target=self.loop,daemon=True); self.th.start(); return self
    def __exit__(self,*_): self.peak=max(self.peak,self.proc.memory_info().rss); self.stop.set(); self.th.join()

def run_one(c,device):
    key=ident(c); base={'run_id':key,**c,'requested_device':device,'status':'done'}; t=time.perf_counter()
    with Monitor() as mon:
        if c.get('rcv1_multilabel'):
            base.update(rcv1_downstream(c,'cpu'));base.update(device='cpu',n_actual=base['n_train']+base['n_test'],runtime_total=time.perf_counter()-t,peak_rss_bytes=mon.peak);return base
        x,y,reason=sample(c)
        if reason: return base|{'status':'skipped','reason':reason}
        n,d=x.shape; real_device='cpu' if sp.issparse(x) or isinstance(x,pd.DataFrame) else device
        if real_device=='cuda':
            import torch
            torch.cuda.reset_peak_memory_stats()
        base.update(n_actual=n,n_raw_features=d,device=real_device)
        if c['method']=='exact_dense' and n>2500:return base|{'status':'skipped','reason':'declared dense reference cap 2500'}
        if c['method'] in ('exact','exact_block') and (n>25000 or n*n*d>35_000_000_000):return base|{'status':'skipped','reason':'declared quadratic reference work cap'}
        if c.get('downstream'): base.update(downstream(x,y,c,real_device))
        else:
            X,_=preprocess(x); X0=X; X=noise(X,c); n,d=X.shape; base['n_features']=d; base['sparse']=sp.issparse(X)
            if sp.issparse(X): real_device='cpu'; base['device']='cpu'
            if c['method'] in ('knn','self_tuned_knn','exact','exact_block','exact_dense') and n*n*d>35_000_000_000: return base|{'status':'skipped','reason':'declared quadratic work cap after encoding'}
            # Cache includes reference graph for E04 only; size bounded by cap.
            r=ranking(X,c,real_device,cache=c['stage']!='E06'); base.update(runtime_method=r['runtime'],graph_bytes=r.get('graph_bytes'),cache_hit=r['cache_hit'],timing=r.get('timing',{}),nnz=r.get('nnz'),min_S=r.get('min_S'),bandwidth=r.get('bandwidth'))
            base.update({k:r.get(k) for k in ('effective_landmarks','effective_rank','factor_representation_bytes','candidate_buffer_bytes','truncation_rank','correction_is_truncated','method_peak_rss_bytes','method_peak_rss_increment_bytes','method_peak_vram_bytes','sketch_cache_hit','logical_component_runtime')}); base['scores']=r['scores']; base['mean_width']=r.get('mean_width'); base['landmark_fit_pool']=r.get('landmark_fit_pool')
            if c['stage']=='E02': base['landmark_coverage']=landmark_coverage(r,y)
            if n<=10000 and n*n*d<=35_000_000_000:
                ref=ranking(X,c|{'method':'exact_block'},real_device); base.update(metrics(ref['scores'],r['scores'])); base['reference_cache_hit']=ref['cache_hit']
                if c['stage']=='E08':
                    clean=ranking(X0,c|{'method':'exact_block'},real_device); base['clean_agreement']=metrics(clean['scores'],r['scores'][:X0.shape[1]])
                if c['stage']=='E04':
                    certs=[]
                    if 'envelope' in r:
                        e=r['envelope'].copy(); e.update(bound_report(r['scores'],e['epsilon_L'],e['epsilon_D'],ref['scores'])); certs.append(e)
                    if 'W' in r and 'W' in ref: certs.append(verified_subspace(X,ref['W'],r['W'],r['scores'],ref['scores']))
                    # Proxy calibration: empirical successive differences versus actual score distortion.
                    proxy=[]
                    for a,b in zip(r.get('history',[]),r.get('history',[])[1:]):
                        valid=np.isfinite(a['scores'])&np.isfinite(b['scores'])&np.isfinite(ref['scores'])
                        for j in np.flatnonzero(valid): proxy.append({'iteration':b['iteration'],'feature':int(j),'proxy':float(abs(b['scores'][j]-a['scores'][j])),'true_error':float(abs(b['scores'][j]-ref['scores'][j]))})
                    base['certificates']=certs; base['proxy_records']=proxy
                if c['stage']=='E12': base['trajectory']=[{k:v for k,v in h.items() if k!='scores'}|metrics(ref['scores'],h['scores']) for h in r.get('history',[])]
            if c['stage']=='E11' and c.get('parameter')=='bandwidth_multiplier' and n<=2500:
                # Separate default-reference fidelity from matched-kernel fidelity.
                default=ranking(X,c|{'method':'exact_block','bandwidth_multiplier':1.},real_device); base['default_kernel_agreement']=metrics(default['scores'],r['scores'])
        if real_device=='cuda':
            import torch
            base['peak_vram_bytes']=int(torch.cuda.max_memory_allocated()); base['peak_vram_reserved_bytes']=int(torch.cuda.max_memory_reserved())
    base.update(runtime_total=time.perf_counter()-t,peak_rss_bytes=mon.peak,rss_baseline_bytes=mon.baseline,peak_rss_increment_bytes=max(0,mon.peak-mon.baseline)); return base

def worker(c,device):
    key=ident(c); db=connect(); db.execute("UPDATE jobs SET state='running',started=? WHERE id=?",(time.time(),key)); db.commit(); error=None
    try: r=run_one(c,device)
    except Exception as exc:
        error=traceback.format_exc(); r={'run_id':key,**c,'status':'failed','error':str(exc),'traceback':error}
    if device=='cuda':
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:pass
    atomic(RES/c['stage']/f'{key}.json',r); db.execute('UPDATE jobs SET state=?,error=?,finished=? WHERE id=?',(r['status'],error,time.time(),key)); db.commit(); db.close(); return key,r['status'],c['stage'],c['dataset'],c['method'],r.get('error',r.get('reason',''))

def status(profile='full'):
    db=connect(); rows=db.execute('SELECT stage,state,count(*) FROM jobs WHERE json_extract(cfg,\'$.profile\')=? GROUP BY stage,state ORDER BY stage,state',(profile,)).fetchall(); db.close(); g={}
    for a,b,n in rows: g.setdefault(a,{})[b]=n
    for a,b in g.items(): log(f'{a}: {b.get("done",0)}/{sum(b.values())} {b}')
    return g

def cuda_available():
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>4*1024**3
    except Exception: return False

def run(profile,workers,device,stages=None,limit=0):
    # Singleton launcher; no resetting jobs belonging to an active controller.
    with (V/'controller.lock').open('w') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('Another V2 controller is running')
        db=connect(); db.execute("UPDATE jobs SET state='pending' WHERE state='running'"); db.commit(); items=[json.loads(r[0]) for r in db.execute("SELECT cfg FROM jobs WHERE state='pending' AND json_extract(cfg,'$.profile')=? ORDER BY stage,id",(profile,))]; db.close()
        if stages: items=[c for c in items if c['stage'] in stages]
        if limit: items=items[:limit]
        invalid={}
        # Construct raw caches serially, never run multiple full CIFAR parses concurrently.
        for ds in sorted({c['dataset'] for c in items if c['dataset'] not in ('synthetic','covertype','rcv1')}):
            try: build_raw(ds)
            except Exception as e: invalid[ds]=str(e); log(f'RAW FAILED {ds}: {e}')
        if invalid:
            db=connect()
            for c in items:
                if c['dataset'] in invalid:
                    key=ident(c); error=invalid[c['dataset']]; atomic(RES/c['stage']/f'{key}.json',{'run_id':key,**c,'status':'failed','error':error}); db.execute("UPDATE jobs SET state='failed',error=? WHERE id=?",(error,key))
            db.commit(); db.close(); items=[c for c in items if c['dataset'] not in invalid]
        use_cuda=device!='cpu' and cuda_available()
        if device=='cuda' and not use_cuda: raise SystemExit('CUDA requested but unavailable')
        # Large jobs run serially; small CPU jobs use bounded pool. Separate phases avoid oversubscription.
        heavy=[c for c in items if c['stage']=='E06' or c['dataset']=='rcv1']; small=[c for c in items if c['stage']!='E06' and c['dataset']!='rcv1']; heavy.sort(key=lambda c:(c['dataset'],c['n'] or 10**9,c['seed'],c['method'])); small.sort(key=lambda c:(c['dataset'],c['stage'],c['seed'],c['method']))
        done=0; total=len(items); log(f'RUN profile={profile} small={len(small)} heavy={len(heavy)} workers={workers} CUDA={use_cuda}')
        def say(r):
            nonlocal done; done+=1; log(f'{done}/{total} '+ ' | '.join(map(str,r)))
        # For an explicitly GPU-only run, all compatible jobs use the single CUDA worker.
        if device=='cuda': heavy=small+heavy; small=[]
        if small:
            with ProcessPoolExecutor(max_workers=max(1,workers),mp_context=mp.get_context('spawn')) as pool:
                iterator=iter(small); pending={}
                def submit():
                    try: c=next(iterator)
                    except StopIteration: return
                    pending[pool.submit(worker,c,'cpu')]=c
                for _ in range(max(1,workers)*2): submit()
                while pending:
                    completed,_=wait(pending,return_when=FIRST_COMPLETED)
                    for f in completed:
                        c=pending.pop(f)
                        try: say(f.result())
                        except Exception as e: log(f'Worker error {ident(c)}: {e}'); raise
                        submit()
        for c in heavy: say(worker(c,'cuda' if use_cuda and c['dataset']!='rcv1' else 'cpu'))
        status(profile)

def flatten(x,prefix=''):
    out={}
    for k,v in x.items():
        if isinstance(v,dict): out.update(flatten(v,prefix+k+'_'))
        elif not isinstance(v,list): out[prefix+k]=v
    return out

def collect(profile):
    groups={k:[] for k in ('runs','downstream','certificates','proxy','trajectories','landmark_coverage')}
    for p in RES.glob('E*/*.json'):
        row=json.loads(p.read_text())
        if row.get('profile')!=profile: continue
        base=flatten({k:v for k,v in row.items() if k not in ('scores','downstream','certificates','proxy_records','trajectory','landmark_coverage','traceback')}); groups['runs'].append(base)
        for k,rk in [('downstream','downstream'),('certificates','certificates'),('proxy','proxy_records'),('trajectories','trajectory'),('landmark_coverage','landmark_coverage')]:
            # V2 report collector fix
            payload = row.get(rk, [])

            if isinstance(payload, list):
                for x in payload:
                    if isinstance(x, dict):
                        groups[k].append(base | flatten(x))
                    else:
                        log(f"WARN invalid result entry: {p.name} {rk}")

            elif isinstance(payload, bool) and rk == "downstream":
                if row.get("status") == "done" and payload:
                    log(f"WARN missing downstream results: {p.name}")

            elif payload is not None:
                log(f"WARN unexpected result type: {p.name} {rk}: {type(payload).__name__}")

    folder=STATS/profile; folder.mkdir(exist_ok=True)
    frames={k:pd.DataFrame(v) for k,v in groups.items()}
    for k,df in frames.items(): df.to_csv(folder/f'{k}.csv',index=False)
    return frames

def holm(ps):
    if not ps:return []
    ps=np.asarray(ps,float); idx=np.argsort(ps); z=np.maximum.accumulate(ps[idx]*(len(ps)-np.arange(len(ps)))).clip(0,1); out=np.empty_like(z); out[idx]=z; return out.tolist()

def statistics(profile):
    frames=collect(profile); r=frames['runs']; folder=STATS/profile
    if r.empty: log('No results'); return
    r.groupby(['stage','status']).size().to_csv(folder/'status.csv'); valid=r[r.status=='done'].copy(); rng=np.random.default_rng(2026)
    measure=[k for k in valid if k in ('spearman','kendall','score_mae','score_rmse','relative_l2','runtime_method','peak_rss_bytes','peak_vram_bytes','method_peak_rss_bytes','method_peak_vram_bytes','graph_bytes') or k.startswith('jaccard_') or k.startswith('precision_')]
    keycols={'E01':['dataset','method'],'E02':['dataset','strategy','method'],'E03':['dataset','method'],'E04':['dataset','method','n_actual'],'E05':['dataset','method'],'E06':['dataset','method','n_actual','device'],'E07':['geometry','method','n_features'],'E08':['dataset','noise','noise_level','method'],'E09':['dataset','imbalance','method'],'E10':['geometry','severity','method'],'E11':['dataset','parameter','parameter_value','method'],'E12':['dataset','refinement','method']}
    for stage,f in valid.groupby('stage'):
        keys=[k for k in keycols[stage] if k in f]; cols=[k for k in measure if k in f and pd.to_numeric(f[k],errors='coerce').notna().any()]
        if keys and cols:
            ff=f.copy(); ff[cols]=ff[cols].apply(pd.to_numeric,errors='coerce')
            # Skip cache-hit RSS and VRAM: these measure loading a cached result, not fresh execution.
            if 'cache_hit' in ff:
                for col in ('peak_rss_bytes','peak_vram_bytes'):
                    if col in ff: ff.loc[ff.cache_hit==True,col]=np.nan
            ff.groupby(keys,dropna=False)[cols].agg(['count','mean','std','median',lambda x:x.quantile(.25),lambda x:x.quantile(.75)]).to_csv(folder/f'{stage}_summary.csv')
    tests=[]; summaries=[]; cd=[]; main=valid[valid.stage=='E01']
    for met in ['spearman','kendall','jaccard_frac_0.05','jaccard_frac_0.1','jaccard_frac_0.2','jaccard_frac_0.5']:
        if met not in main: continue
        a=main[~main.method.isin(['exact_dense','exact_block','exact'])].copy(); a[met]=pd.to_numeric(a[met],errors='coerce'); p=a.pivot_table(index='dataset',columns='method',values=met,aggfunc='mean')
        for m in p:
            z=p[m].dropna().to_numpy()
            if len(z):
                boot=np.mean(rng.choice(z,(2000,len(z)),replace=True),axis=1); summaries.append(dict(metric=met,method=m,datasets=len(z),mean=z.mean(),sd=z.std(ddof=1) if len(z)>1 else None,median=np.median(z),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
        paired=p.dropna()
        if len(paired)>=5 and paired.shape[1]>=3:
            f=friedmanchisquare(*[paired[c] for c in paired]); tests.append(dict(metric=met,test='friedman',n=len(paired),statistic=f.statistic,p=f.pvalue))
            ranks=np.array([rankdata(-row) for row in paired.values]); cd.extend(dict(metric=met,method=m,average_rank=float(ranks[:,i].mean()),n_datasets=len(paired)) for i,m in enumerate(paired.columns))
        if 'clfs' not in p: continue
        for m in p:
            if m=='clfs': continue
            pair=p[['clfs',m]].dropna(); diff=(pair.clfs-pair[m]).to_numpy();
            if len(diff)<5: continue
            w=wilcoxon(diff) if np.any(diff!=0) else None; nz=diff[diff!=0]; ranks=rankdata(abs(nz)); effect=float(np.sum(np.sign(nz)*ranks)/ranks.sum()) if len(nz) else 0.; boot=np.mean(rng.choice(diff,(2000,len(diff)),replace=True),axis=1)
            tests.append(dict(metric=met,test='wilcoxon',method=m,n=len(diff),statistic=float(w.statistic) if w else 0.,p=float(w.pvalue) if w else 1.,rank_biserial=effect,mean_difference=diff.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum())))
    # Holm across all pairwise tests, not only favorable metrics.
    candidates=[x for x in tests if x['test']=='wilcoxon']
    for x,pv in zip(candidates,holm([x['p'] for x in candidates])): x['p_holm']=pv
    pd.DataFrame(summaries).to_csv(folder/'E13_bootstrap.csv',index=False); pd.DataFrame(tests).to_csv(folder/'E13_tests.csv',index=False); pd.DataFrame(cd).to_csv(folder/'E13_average_ranks.csv',index=False)
    ce=frames['certificates']; cs=[]
    if not ce.empty:
        for (kind,m),g in ce.groupby(['kind','method']):
            row=dict(kind=kind,method=m,runs=len(g),applicable=int((g.applicable==True).sum()));
            for k in g.columns:
                if k.startswith(('certified_','violation_')): row[k+'_count']=int((g[k]==True).sum());row[k+'_tested']=int(g[k].notna().sum())
            cs.append(row)
        pd.DataFrame(cs).to_csv(folder/'E04_certificate_summary.csv',index=False)
    proxy=frames['proxy']; records=[]
    if not proxy.empty:
        from scipy.stats import spearmanr
        for (ds,m),p in proxy.groupby(['dataset','method']): records.append(dict(dataset=ds,method=m,n=len(p),spearman_proxy_error=float(spearmanr(p.proxy,p.true_error).statistic),false_stability_rate_at_005=float(np.mean(p.loc[p.proxy<=.005,'true_error']>.005)) if (p.proxy<=.005).any() else None))
    pd.DataFrame(records).to_csv(folder/'E04_proxy_calibration.csv',index=False)
    log(f'STATS {folder} ({len(valid)} completed runs)')

def figures(profile):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.facecolor':'#FAF8F1','axes.facecolor':'#FCFAF5','savefig.facecolor':'#FAF8F1','font.size':12,'axes.labelsize':14,'axes.titlesize':15,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    frames=collect(profile); r=frames['runs']; folder=FIG/profile; folder.mkdir(exist_ok=True)
    if r.empty:return
    r=r[r.status=='done']; pal=plt.cm.viridis(np.linspace(.1,.9,24))
    def save(fig,name):
        fig.tight_layout()
        for ext in ('pdf','png'):fig.savefig(folder/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    def box(f,group,met,name):
        if f.empty or group not in f or met not in f:return
        data=[(str(k),pd.to_numeric(g[met],errors='coerce').dropna().to_numpy()) for k,g in f.groupby(group)]; data=[x for x in data if len(x[1])]
        if not data:return
        fig,ax=plt.subplots(figsize=(max(8,min(16,1.0*len(data))),5.4)); bp=ax.boxplot([v for _,v in data],patch_artist=True,showfliers=False); ax.set_xticks(np.arange(1,len(data)+1),[k for k,_ in data],rotation=35,ha='right'); ax.set_ylabel(met.replace('_',' ')); ax.grid(axis='y',alpha=.2)
        for i,p in enumerate(bp['boxes']):p.set_facecolor(pal[i%24]);p.set_alpha(.7)
        save(fig,name)
    def curves(f,group,x,y,name,logxy=False):
        if f.empty or any(k not in f for k in (group,x,y)):return
        fig,ax=plt.subplots(figsize=(8,5.4)); count=0
        for i,(m,g) in enumerate(f.groupby(group)):
            g=g.copy();g[y]=pd.to_numeric(g[y],errors='coerce');a=g.groupby(x)[y].median().dropna()
            if a.empty:continue
            ax.plot(a.index,a.values,'o-',label=str(m),color=pal[i%24],lw=2);count+=1
        if not count:plt.close(fig);return
        if logxy:ax.set_xscale('log');ax.set_yscale('log')
        ax.set_xlabel(x.replace('_',' '));ax.set_ylabel(y.replace('_',' '));ax.grid(alpha=.2);ax.legend(fontsize=9);save(fig,name)
    for st,group in [('E01','method'),('E02','strategy'),('E03','method'),('E04','method')]:
        for met in ('spearman','kendall','jaccard_frac_0.2'):box(r[r.stage==st],group,met,f'{st}_{met}')
    # Never pool incompatible datasets, methods or scales for timing.
    for (ds,dev),g in r[r.stage=='E06'].groupby(['dataset','device']):
        for y in ('runtime_method','method_peak_rss_bytes','graph_bytes','method_peak_vram_bytes'):
            cur=g[g.cache_hit!=True] if y.startswith('peak_') and 'cache_hit' in g else g
            curves(cur,'method','n_actual',y,f'E06_{ds}_{dev}_{y}',True)
    for gname,g in r[r.stage=='E07'].groupby('geometry'):curves(g,'method','n_features','runtime_method',f'E07_{gname}_runtime',True)
    for st,x,groups in [('E08','noise_level',['dataset','noise']),('E09','imbalance',['dataset']),('E10','severity',['geometry']),('E11','parameter_value',['dataset','parameter'])]:
        f=r[r.stage==st]
        if f.empty or any(k not in f for k in groups):continue
        for label,g in f.groupby(groups):
            if st=='E11' and g.parameter.iloc[0]=='joint_m_q':continue
            label='_'.join(map(str,label if isinstance(label,tuple) else (label,)));curves(g,'method',x,'spearman',f'{st}_{label}')
    ds=frames['downstream'];
    if not ds.empty:
        for (stage,clf),g in ds.groupby(['stage','classifier']):
            for y in ('macro_f1','balanced_accuracy','nmi','ari'):
                if y not in g:continue
                # dataset means within each fraction, then equally weighted across datasets.
                a=g.groupby(['dataset','method','fraction'])[y].mean().reset_index();curves(a,'method','fraction',y,f'{stage}_{clf}_{y}')
    tr=frames['trajectories'];
    if not tr.empty:
        for ds,g in tr.groupby('dataset'):curves(g,'refinement','nnz','spearman',f'E12_{ds}_equal_edges')
    ce=frames['certificates'];
    if not ce.empty:
        for kind,g in ce.groupby('kind'):box(g,'method','epsilon_L',f'E04_{kind}_epsilon_L');box(g,'method','epsilon_D',f'E04_{kind}_epsilon_D')
    rankfile=STATS/profile/'E13_average_ranks.csv'
    if rankfile.exists() and rankfile.stat().st_size>5:
        from scipy.stats import studentized_range
        ranks=pd.read_csv(rankfile)
        for metric,rg in ranks.groupby('metric'):
            rg=rg.sort_values('average_rank'); k=len(rg); n=int(rg.n_datasets.iloc[0]); cd=float(studentized_range.ppf(.95,k,np.inf)/np.sqrt(2)*np.sqrt(k*(k+1)/(6*n))); fig,ax=plt.subplots(figsize=(9,max(3,.34*k))); ax.scatter(rg.average_rank,np.arange(k),c=pal[:k],s=75); ax.set_yticks(np.arange(k),rg.method); ax.invert_yaxis(); ax.set_xlabel('Friedman mean rank (lower is better)'); ax.set_xlim(.5,k+1); ax.text(.99,.97,f'Descriptive Nemenyi CD: {cd:.2f} | N={n}',transform=ax.transAxes,ha='right',va='top',fontsize=10); ax.grid(axis='x',alpha=.2);save(fig,f'E13_rank_{metric}')
    log(f'FIGURES {folder}')

def reproducibility():
    import sklearn,scipy
    deps=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True).stdout;(REPORT/'environment_freeze.txt').write_text(deps)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('clfs_v2*.py')}
    atomic(REPORT/'E14_reproducibility.json',dict(version=VERSION,python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,hashes=hashes,manifest_sha256=hashlib.sha256((ROOT/'reports/dataset_manifest.json').read_bytes()).hexdigest(),settings={'exact_reference':'dense RBF including self-loops','preprocessing':'training-only median imputation/one-hot/standardize; sparse numeric missing set to zero; variance before scaling','seeds':list(range(10)),'landmarks':256,'large_minibatch_fit_pool_cap':50000,'rank':64,'initial_k':8,'max_k':20,'coverage':'label-free adaptations of radius coverage and Fermat p=2 path distance','named_external_methods':'adapted graph families only, not verified paper reproductions','certificate':'analytic anchor radius sufficient bound and reference-assisted numerical subspace verification','timing':'method runtime cached separately; sampled peak process RSS for fresh results','sparse_backend':'CPU CSR, no complete densification'}))

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['init','run','status','stats','figures','report','retry']);p.add_argument('--profile',choices=['smoke','full'],default='full');p.add_argument('--workers',type=int,default=8);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--stages',nargs='*');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    if a.command=='init':init(a.profile);reproducibility()
    elif a.command=='run':run(a.profile,a.workers,a.device,a.stages,a.limit)
    elif a.command=='status':status(a.profile)
    elif a.command=='stats':statistics(a.profile)
    elif a.command=='figures':figures(a.profile)
    elif a.command=='report':statistics(a.profile);figures(a.profile);reproducibility()
    elif a.command=='retry':
        with (V/'controller.lock').open('w') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);db=connect();db.execute("UPDATE jobs SET state='pending',error=NULL WHERE state='failed' AND json_extract(cfg,'$.profile')=?",(a.profile,));db.commit();status(a.profile)
if __name__=='__main__':main()
