"""V2-compatible local readers, copied from the original V2 source; V2 cache is read-only."""
import os,re,json,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import scipy.sparse as sp
from scipy.io import arff
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.datasets import make_classification,make_blobs,make_moons
ROOT=Path(os.environ.get('CLFS_ROOT','/home/tahiti/CLFS_Revision'))
DATA=ROOT/'datasets'; RAW=ROOT/'V5/raw_cache'; LEGACY_RAW=ROOT/'V2/raw_cache'
RAW.mkdir(parents=True,exist_ok=True)
def log(s): print(time.strftime('[%H:%M:%S]'),s,flush=True)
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
    if path.exists() or (LEGACY_RAW/f'{ds}.joblib').exists(): return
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
    build_raw(ds)
    p=LEGACY_RAW/f'{ds}.joblib'
    return joblib.load(p if p.exists() else RAW/f'{ds}.joblib',mmap_mode='r')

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
