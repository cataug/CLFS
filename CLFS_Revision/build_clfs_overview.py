#!/usr/bin/env python3
"""CLFS publication overview: read-only aggregation of full experimental reports.
No computation of new graph scores. All version identifiers are internal provenance only.
Default writes 20 compact, multi-panel PDF/PNG figures and their source tables to CLFS_Revision/FIGURES.
"""
from pathlib import Path
import argparse, json, sqlite3, hashlib, warnings, math, sys, re, traceback, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter
from scipy.stats import wilcoxon

BG='#FAF8F2'; PANEL='#FCF8F1'; GRID='#D7D4C9'; BLACK='#171916'; TEAL='#23888A'
CM=plt.get_cmap('viridis')
DIV=LinearSegmentedColormap.from_list('clfs_signed',['#443983','#FAF8F2','#158C80'],N=256)
CMAP=CM.copy();CMAP.set_bad('#DFDCD3')
DIV.set_bad('#DFDCD3')
plt.rcParams.update({
 'figure.facecolor':BG,'axes.facecolor':PANEL,'savefig.facecolor':BG,'font.family':'DejaVu Sans',
 'font.size':16.8,'axes.labelsize':16.8,'axes.titlesize':19.6,'axes.titleweight':'semibold',
 'axes.edgecolor':BLACK,'axes.linewidth':1.05,'axes.labelcolor':BLACK,'text.color':BLACK,
 'xtick.color':BLACK,'ytick.color':BLACK,'xtick.labelsize':14.7,'ytick.labelsize':14.7,
 'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'legend.fontsize':14.7,
 'pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':125,'savefig.dpi':240,
 'axes.grid':False,'mathtext.fontset':'dejavusans'
})
J='jaccard_frac_0.2'; S='spearman'; MAE='score_mae'
# Short, fixed, semantically meaningful names. The same method has the same label across panels.
NAMES={
 'nystrom':'Nyström','nys_diag':'Nyström-Diag','nys_cone':'Nyström-Cone',
 'exact':'Exact LS','exact_block':'Exact LS','exact_dense':'Exact dense',
 'legacy_exact_dense':'Dense LS (legacy)','legacy_exact_block':'Blocked LS (legacy)',
 'anchor':'Anchor','v2_anchor':'Anchor','anchor_adaptive':'Anchor-Adaptive',
 'knn':'kNN graph','self_tuned_knn':'Self-tuned kNN',
 'clfs':'CLFS-Sens','v2_clfs':'CLFS-Sens','clfs_fixed':'CLFS-Fixed','v2_fixed':'CLFS-Fixed',
 'clfs_uniform':'CLFS-Uniform','clfs_random':'CLFS-Random','clfs_global':'CLFS-Global','v2_global':'CLFS-Global',
 'clfs_nonnegative':'CLFS-Clip','v2_nonnegative':'CLFS-Clip',
 'bipartite_adapt':'Bipartite graph','rep_knn_adapt':'Rep-kNN','structural_adapt':'Structural graph',
 'gravity_adapt':'Gravity graph','dispersion_adapt':'Dispersion graph',
 'v3_full':'CLFS-Full','v3_clipped':'CLFS-SpectralClip','v3_rbf_factor':'CLFS-RBF',
 'v3_nmf':'CLFS-Positive','v3_adaptive':'CLFS-Probe',
 'v4_score':'CLFS-Score','v4_ungated':'CLFS-ScoreFree','v5_rank':'CLFS-Rank',
 'v5_hybrid':'CLFS-Cone','v5_adaptive':'CLFS-Allocate',
 'all':'All features','random':'Random','variance':'Variance','fisher':'Fisher',
 'lloyd_random':'Lloyd (random)','lloyd_plus':'Lloyd (+ +)','kmeans++':'k-means++',
 'farthest':'Farthest-first','probcover_adapt':'ProbCover-style','fermat_cover_adapt':'Fermat-style','minibatch':'Mini-batch k-means',
 'random_strategy':'Random','distance':'Distance','residual':'Residual','sensitivity':'Sensitivity',
 'probe_sensitivity':'Sensitivity + gate','probe_distance':'Distance + gate','probe_random':'Random + gate','probe_ungated':'Sensitivity, no gate','probe_fixed':'Fixed positive',
 'hierarchical_boundary':'Boundary hierarchy','hierarchical_geometric':'Geometric hierarchy','legacy_v3':'Static intervals',
 'probabilistic':'Uniform sampling','probabilistic_cv':'Residual CV','individual_rank':'Rank: individual','gap_rank':'Rank: gap-aware',
 'individual_hybrid':'Cone: individual','gap_hybrid':'Cone: gap-aware',
 'logistic':'LR','random_forest':'RF','knn5':'5-NN','kmeans':'k-means','ovr_logistic':'OvR logistic'
}
# Original and later clipping variants retain distinct labels because their implementations differ.
COLORS={
 'nystrom':'#3D347D','nys_diag':'#5C4B9D','nys_cone':'#445D86',
 'exact':'#242321','exact_block':'#242321','exact_dense':'#555453',
 'legacy_exact_dense':'#777168','legacy_exact_block':'#A29A85',
 'anchor':'#54779C','v2_anchor':'#54779C','anchor_adaptive':'#6084A3',
 'clfs':'#21918C','v2_clfs':'#21918C','clfs_fixed':'#347E84','v2_fixed':'#347E84',
 'clfs_nonnegative':'#3B8E79','v2_nonnegative':'#3B8E79',
 'v3_nmf':'#23948B','v3_adaptive':'#44A36F','v3_full':'#467D87','v3_clipped':'#577F66','v3_rbf_factor':'#7A9760',
 'v4_score':'#13834C','v4_ungated':'#75A885','v5_rank':'#318F21','v5_hybrid':'#A2B544','v5_adaptive':'#C3A233',
 'random':'#9D9686','variance':'#A58455','fisher':'#9E7656','all':'#474844',
 'individual_rank':'#8173A8','gap_rank':'#218842','individual_hybrid':'#7F8BAC','gap_hybrid':'#A2B544',
 'hierarchical_boundary':'#268B82','hierarchical_geometric':'#4C6788','legacy_v3':'#746F70',
 'probabilistic':'#45377E','probabilistic_cv':'#85A736'
}
MARKERS=['o','s','^','D','v','P','X','<','>','h','p']
STUDY={'E01':'CC18 ranking','E02':'Representative selection','E03':'Graph components','E04':'Operator-bound assessment','E05':'Broad downstream evaluation','E06':'Sample-size scaling','E07':'Feature-dimension scaling','E08':'Noise sensitivity','E09':'Class imbalance','E10':'Irregular geometry','E11':'Parameter sensitivity','E12':'Refinement policies',
 'V31':'Positive-factor confirmation','V32':'Probe-gated refinement','V33':'Static interval certification','V34':'Exact-reference audit','V35':'Positive-factor downstream','V36':'Positive-factor robustness','V37':'Positive-factor scaling','V38':'Positive-factor storage budget','V39':'Bandwidth sensitivity',
 'V41':'Score-aware confirmation','V42':'Hierarchical/residual certification','V43':'Score-aware storage budget','V44':'Score-aware downstream','V45':'Score-aware robustness','V46':'Score-aware scaling',
 'V51':'Rank-aware confirmation','V52':'Rank-aware storage budget','V53':'Paired-gap certification','V54':'Rank-aware downstream','V55':'Rank-aware robustness','V56':'Full-data spectral scaling'}
THEME={
 'E01':'Ranking & score fidelity','V31':'Ranking & score fidelity','V41':'Ranking & score fidelity','V51':'Ranking & score fidelity',
 'E02':'Representative selection','E03':'Components & refinement','E12':'Components & refinement','V32':'Components & refinement',
 'E04':'Certification & verification','V33':'Certification & verification','V34':'Certification & verification','V42':'Certification & verification','V53':'Certification & verification',
 'E05':'Downstream learning','V35':'Downstream learning','V44':'Downstream learning','V54':'Downstream learning',
 'E06':'Sample-size scaling','V37':'Sample-size scaling','V46':'Sample-size scaling','V56':'Sample-size scaling',
 'E07':'Robustness & dimension','E08':'Robustness & dimension','E09':'Robustness & dimension','E10':'Robustness & dimension','V36':'Robustness & dimension','V45':'Robustness & dimension','V55':'Robustness & dimension',
 'E11':'Parameter selection','V39':'Parameter selection','TUNE':'Parameter selection',
 'V38':'Equal storage budgets','V43':'Equal storage budgets','V52':'Equal storage budgets'}
DATA_NAMES={'554':'MNIST','40996':'Fashion-MNIST','40923':'Devnagari','40927':'CIFAR-10','covertype':'Covertype','rcv1':'RCV1','synthetic':'Synthetic','23517':'OpenML 23517'}
CORE=['nystrom','nys_diag','nys_cone','v3_nmf','v4_score','v5_rank','v5_hybrid','v5_adaptive']
ROOT=None; OUT=None; TABLES=None; STORE=None; PROFILE='full'; NOTES=[]; FIGURES=[]; USED=[]
def label(m):return NAMES.get(str(m),str(m).replace('_',' ').replace('v2 ','').replace('v3 ','').replace('v4 ','').replace('v5 ',''))
def color(m):
    if m in COLORS:return COLORS[m]
    return CM(.12+.73*(int(hashlib.sha256(str(m).encode()).hexdigest()[:8],16)%1000)/999)
def marker(m):return MARKERS[int(hashlib.sha256(str(m).encode()).hexdigest()[:8],16)%len(MARKERS)]
def name_ds(ds):return DATA_NAMES.get(str(ds),'OpenML '+str(ds) if str(ds).isdigit() else str(ds))
def note(s):NOTES.append(str(s));print('[NOTE]',s,flush=True)
def nval(s):
    if not isinstance(s,pd.Series):s=pd.Series(s)
    if pd.api.types.is_bool_dtype(s):return s.astype(float)
    if pd.api.types.is_numeric_dtype(s):return pd.to_numeric(s,errors='coerce').replace([np.inf,-np.inf],np.nan)
    return pd.to_numeric(s.astype(str).str.strip().str.lower().replace({'true':'1','false':'0'}),errors='coerce').replace([np.inf,-np.inf],np.nan)
def num(d,col):return nval(d[col]) if col in d else pd.Series(np.nan,index=d.index,dtype=float)
def val(d,c,v):return d[d[c].eq(v)] if c in d else d.iloc[:0]
def eqnum(d,c,x):return d[np.isclose(num(d,c),x,rtol=0,atol=1e-8,equal_nan=False)]
def nonempty(d,c):return d[d[c].notna()] if c in d else d.iloc[:0]
def boolcol(d,c):return num(d,c).fillna(0).astype(bool)
def keep(d,ms):return d[d.method.isin(ms)] if 'method' in d else d.iloc[:0]
def available(d,ms=None):
    if 'method' not in d:return []
    present=set(d.method.dropna().astype(str));return [m for m in (ms if ms is not None else sorted(present,key=label)) if m in present]
def norm(d):
    if d.empty:return d.copy()
    d=d.copy()
    for c in ('dataset','method','stage','run_id','status','profile','device'):
        if c in d:d[c]=d[c].astype(str).str.replace(r'(?<=\d)\.0$','',regex=True) if c=='dataset' else d[c].astype(str)
    if 'profile' in d:d=d[d.profile==PROFILE].copy()
    return d
def flatten(r,prefix=''):
    o={}
    for k,v in r.items():
        key=prefix+str(k)
        if isinstance(v,dict):o.update(flatten(v,key+'_'))
        elif not isinstance(v,(list,tuple)):o[key]=v
    return o
def raw_view(base,version,ids=None):
    result={k:[] for k in ('runs','downstream','certificates','proxy','trajectories','landmark_coverage','refinement_history','factor_history','certificate_history')}
    if ids is None:files=sorted((base/'results').glob('E*/*.json' if version=='V2' else '*.json'))
    else:
        files=[]
        for rid,st in ids:
            f=base/'results'/st/(rid+'.json') if version=='V2' else base/'results'/(rid+'.json')
            if f.is_file():files.append(f)
    for f in files:
        try:r=json.loads(f.read_text())
        except Exception as e:note(f'Unreadable result {f.name}: {e}');continue
        if r.get('profile')!=PROFILE:continue
        b=flatten({k:v for k,v in r.items() if k not in ('downstream','history','cert_history','scores','initial_scores','certificates','proxy_records','trajectory','landmark_coverage','traceback')});b.setdefault('run_id',f.stem)
        result['runs'].append(b)
        if r.get('status')!='done':continue
        for to,orig in [('downstream','downstream'),('certificates','certificates'),('proxy','proxy_records'),('trajectories','trajectory'),('landmark_coverage','landmark_coverage'),('refinement_history' if version=='V3' else 'factor_history','history'),('certificate_history','cert_history')]:
            li=r.get(orig)
            if isinstance(li,list):
                result[to].extend(b|flatten(x) for x in li if isinstance(x,dict))
    return {k:norm(pd.DataFrame(v)) for k,v in result.items()}
class Store:
    def __init__(self,root,raw=False):
        self.root=root;self.frames={};self.status=[];self.sources=[];self.raw=raw
        for ver in ('V2','V3','V4','V5'):
            base=root/ver;stats=base/'STATS'/PROFILE;db=base/'queue.sqlite';queue=pd.DataFrame()
            if db.is_file():
                try:
                    con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
                    query="select id as run_id,stage,state as status,cfg from jobs where "+("json_extract(cfg,'$.profile')=?" if ver=='V2' else 'profile=?')
                    queue=pd.read_sql_query(query,con,params=(PROFILE,));con.close()
                    if not queue.empty:
                        cfg=pd.DataFrame([json.loads(s) for s in queue.cfg]);queue=queue.drop(columns='cfg')
                        for c in ('dataset','method','seed','profile'):
                            if c in cfg:queue[c]=cfg[c]
                        queue=norm(queue);self.sources.append(str(db))
                except Exception as e:note(f'Could not read queue: {db}: {e}')
            rawcache=None;data={}
            for kind in ('runs','downstream','certificates','proxy','trajectories','landmark_coverage','refinement_history','factor_history','certificate_history'):
                f=stats/(kind+'.csv');d=pd.DataFrame()
                if not raw and f.is_file() and f.stat().st_size>5:
                    try:
                        # Preserve dataset and job IDs; numeric fields remain inferred.
                        d=norm(pd.read_csv(f,low_memory=False,dtype={'dataset':str,'run_id':str}));self.sources.append(str(f))
                    except Exception as e:note(f'Could not read {f}: {e}')
                if (kind=='runs' and d.empty) or raw:
                    if rawcache is None:rawcache=raw_view(base,ver);self.sources.append(str(base/'results'))
                    d=rawcache[kind]
                elif d.empty and rawcache is not None:d=rawcache[kind]
                data[kind]=d
            # Reconcile a report that predates completed queue entries. Raw fallback only for missing jobs.
            if not queue.empty:
                declared=queue.set_index('run_id').status
                runs=data['runs'];seen=set(runs.run_id) if 'run_id' in runs else set()
                missing=queue[(queue.status=='done')&(~queue.run_id.isin(seen))]
                if not missing.empty:
                    note(f'{len(missing)} completed jobs absent from {stats}; recovering their result JSON.')
                    delta=raw_view(base,ver,list(missing[['run_id','stage']].itertuples(index=False,name=None)))
                    for kind in data:
                        if not delta[kind].empty:data[kind]=pd.concat([data[kind],delta[kind]],ignore_index=True,sort=False)
                for k,d in data.items():
                    if 'run_id' in d:
                        d=d.copy();mapped=d.run_id.map(declared);d['status']=mapped.fillna(d['status'] if 'status' in d else 'done')
                        data[k]=d
            else:
                queue=data['runs'][[c for c in ('run_id','stage','method','dataset','status') if c in data['runs']]].copy()
            if not queue.empty:
                queue['source']=ver;self.status.append(queue)
            for k,d in data.items():
                if not d.empty:
                    d=d.copy();d['_source']=ver
                    if k=='runs' and 'run_id' in d:d=d.drop_duplicates('run_id',keep='last')
                    if 'status' in d:d=d[d.status=='done'].copy()
                    self.frames[ver,k]=d
            print(f'[INPUT] {ver}: {len(data["runs"])} result rows, {len(queue)} queue records',flush=True)
        self.coverage=pd.concat(self.status,ignore_index=True,sort=False) if self.status else pd.DataFrame()
    def get(self,stage,kind='runs',source=None):
        out=[]
        for (ver,k),d in self.frames.items():
            if k!=kind or (source is not None and ver!=source):continue
            if 'stage' in d:
                f=d[d.stage==stage]
                if not f.empty:out.append(f)
        return pd.concat(out,ignore_index=True,sort=False) if out else pd.DataFrame()
def get(stage,kind='runs',source=None):return STORE.get(stage,kind,source)
def default_subset(d):
    # Main confirmation and scaling only; no tuning records.
    return d
def table(name,d):
    if d is None or d.empty:return
    q=d.copy()
    if 'method' in q:q['method_name']=q.method.map(label)
    if 'stage' in q:q['protocol']=q.stage.map(STUDY).fillna(q.stage.map(lambda s:'Tuning' if s=='TUNE' else 'Other'))
    q.to_csv(TABLES/(name+'.csv'),index=False);USED.append(str(TABLES/(name+'.csv')))
def axis(ax,title=None,xlabel=None,ylabel=None,grid='y'):
    if title:ax.set_title(title,loc='left',pad=10)
    if xlabel:ax.set_xlabel(xlabel)
    if ylabel:ax.set_ylabel(ylabel)
    if grid:ax.grid(axis=grid,color=GRID,linewidth=.7,alpha=.60);ax.set_axisbelow(True)
    return ax
def empty(ax,why='No eligible matched observations'):
    ax.set_xticks([]);ax.set_yticks([]);ax.spines[['left','bottom']].set_visible(False);NOTES.append('Empty panel: '+(ax.get_title(loc='left') or 'untitled')+' — '+why)
    ax.text(.5,.5,why,ha='center',va='center',transform=ax.transAxes,color='#68675F',fontsize=15.4,wrap=True)
# Publication typography: every existing font is 1.4x its original point size.
# Layout is measured at export time, not estimated from the number of characters.
NUMBER_BOX=dict(boxstyle='round,pad=0.16,rounding_size=0.14',facecolor='#FFFEF9',
                edgecolor='#8A887E',linewidth=.65,alpha=.97)

def number_tag(ax,x,y,value,*,fontsize=12.6,ha='center',gid='clfs-number'):
    t=ax.text(x,y,value,ha=ha,va='center',color=BLACK,fontsize=fontsize,
              fontweight='semibold',bbox=NUMBER_BOX,zorder=8,clip_on=False)
    t.set_gid(gid)
    return t

def text_width(renderer,txt,font):
    return renderer.get_text_width_height_descent(txt,font,ismath=False)[0]

def measured_wrap(renderer,txt,font,max_px):
    # Preserve intentional line breaks; never split words or scientific identifiers.
    out=[]
    for paragraph in str(txt).split('\n'):
        current=''
        for word in paragraph.split():
            proposal=(current+' '+word).strip()
            if current and text_width(renderer,proposal,font)>max_px:
                out.append(current);current=word
            else:current=proposal
        out.append(current)
    return '\n'.join(out)

def restore_legend(ax,source,renderer):
    handles,labels,size=source
    if not labels:return
    # Size columns using measured widths of labels plus marker and spacing.
    # A legend has its own strip above the plotting area and below its panel title.
    available=max(ax.bbox.width,125)
    pxperpt=ax.figure.dpi/72
    lengths=[text_width(renderer,l,matplotlib.font_manager.FontProperties(size=size))+
             size*pxperpt*3.1 for l in labels]
    cols=1
    for nc in range(min(4,len(labels)),0,-1):
        if nc>2 and len(labels)>nc and len(labels)%nc==1:continue
        widths=[max(chunk) for chunk in np.array_split(lengths,nc) if len(chunk)]
        if sum(widths)+size*pxperpt*.8*(nc-1)<available*.96:
            cols=nc;break
    old=ax.get_legend()
    if old is not None:old.remove()
    lg=ax.legend(handles,labels,ncol=cols,loc='lower center',
                 bbox_to_anchor=(.5,1.015),borderaxespad=0,frameon=False,
                 fontsize=size,handlelength=1.75,handletextpad=.45,
                 columnspacing=.85,labelspacing=.40,borderpad=.24)
    lg.set_in_layout(True)
    return lg

def _overlap(a,b,threshold=2.0):
    return min(a.x1,b.x1)-max(a.x0,b.x0)>threshold and min(a.y1,b.y1)-max(a.y0,b.y0)>threshold

def tick_boxes(ax,renderer,which):
    texts=ax.get_xticklabels() if which=='x' else ax.get_yticklabels()
    return [t.get_window_extent(renderer) for t in texts if t.get_visible() and t.get_text().strip()]

def collisions(fig,renderer):
    # Returns measured expansion needs. Matrices are tested with the full numeric bbox.
    gx=gy=1.;issues=[]
    for ax in fig.axes:
        if not ax.get_visible():continue
        for direction in ('x','y'):
            boxes=tick_boxes(ax,renderer,direction)
            if any(_overlap(a,b) for i,a in enumerate(boxes) for b in boxes[i+1:]):
                issues.append('crowded '+direction+' ticks')
                if direction=='x':
                    # Fixed numeric tick locations on log axes need extra room;
                    # rotation makes them readable without hiding observations.
                    if all(abs(t.get_rotation())<1 for t in ax.get_xticklabels()):
                        plt.setp(ax.get_xticklabels(),rotation=35,ha='right',rotation_mode='anchor')
                        gx=max(gx,1.04);gy=max(gy,1.08)
                    else:gx=max(gx,1.16)
                else:gy=max(gy,1.15)
        lg=ax.get_legend()
        if lg is not None:
            b=lg.get_window_extent(renderer)
            if b.width>ax.bbox.width*.99:
                gx=max(gx,min(1.7,b.width/max(1,ax.bbox.width)*1.13));issues.append('wide legend')
            titles=[t for t in (ax.title,ax._left_title,ax._right_title) if t.get_text()]
            if any(_overlap(t.get_window_extent(renderer),b) for t in titles):
                gy=max(gy,1.12);issues.append('title/legend')
        if ax.images:
            cell_texts=[t for t in ax.texts if t.get_gid()=='clfs-cell']
            if cell_texts:
                mat=ax.images[0].get_array()
                cw=ax.bbox.width/mat.shape[1];ch=ax.bbox.height/mat.shape[0]
                for t in cell_texts:
                    b=t.get_bbox_patch().get_window_extent(renderer)
                    if b.width>cw*.91:gx=max(gx,min(1.8,b.width/max(1,cw)*1.13));issues.append('matrix cell width')
                    if b.height>ch*.91:gy=max(gy,min(1.8,b.height/max(1,ch)*1.13));issues.append('matrix cell height')
        # Numeric bar labels must not touch their neighbors.
        tags=[t.get_bbox_patch().get_window_extent(renderer) for t in ax.texts
              if t.get_gid() in ('clfs-count','clfs-share')]
        if any(_overlap(a,b) for i,a in enumerate(tags) for b in tags[i+1:]):
            gx=max(gx,1.22);gy=max(gy,1.10);issues.append('bar annotations')
    return gx,gy,sorted(set(issues))

def publication_layout(fig,key,caption):
    # Wider panels accommodate actual larger fonts. The dense classifier matrix
    # has 12 annotated columns per panel and therefore needs extra horizontal space.
    w,h=fig.get_size_inches()
    fig.set_size_inches(w*(1.38 if key.startswith('16_') else 1.15),
                        h*(1.30 if key.startswith('16_') else 1.25),forward=True)
    titles={ax:[(t,t.get_text()) for t in (ax.title,ax._left_title,ax._right_title) if t.get_text()]
            for ax in fig.axes}
    labels={ax:[(ax.xaxis.label,ax.get_xlabel(),'x'),(ax.yaxis.label,ax.get_ylabel(),'y')]
            for ax in fig.axes}
    legend_sources={}
    for ax in fig.axes:
        lg=ax.get_legend()
        if lg is None:continue
        handles=getattr(lg,'legend_handles',getattr(lg,'legendHandles',[]))
        texts=lg.get_texts()
        if len(handles)==len(texts) and texts:
            legend_sources[ax]=(list(handles),[t.get_text() for t in texts],texts[0].get_fontsize())
    note=fig.text(.016,.012,caption,fontsize=13.16,color='#4A4E46',
                  va='bottom',ha='left')
    note.set_in_layout(False)
    remaining=[]
    for attempt in range(5):
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        # Iterative layout: repeat after reflow because axes widths change after tight_layout.
        for _ in range(2):
            pads={};rowpads={}
            for ax in fig.axes:
                lg=restore_legend(ax,legend_sources[ax],renderer) if ax in legend_sources else None
                pad=lg.get_window_extent(renderer).height/fig.dpi*72+16 if lg is not None else 12
                spec=ax.get_subplotspec() if hasattr(ax,'get_subplotspec') else None
                row=(spec.rowspan.start if spec is not None else id(ax))
                pads[ax]=row
                if titles[ax]:rowpads[row]=max(pad,rowpads.get(row,12.))
            for ax in fig.axes:
                pad=rowpads.get(pads[ax],12.)
                for title,original in titles[ax]:
                    wrapped=measured_wrap(renderer,original,title.get_fontproperties(),max(90,ax.bbox.width*.96))
                    loc='left' if title is ax._left_title else ('right' if title is ax._right_title else 'center')
                    ax.set_title(wrapped,loc=loc,pad=pad)
                for text,original,orientation in labels[ax]:
                    if not original:continue
                    span=ax.bbox.width if orientation=='x' else ax.bbox.height
                    text.set_text(measured_wrap(renderer,original,text.get_fontproperties(),max(90,span*.96)))
            note.set_text(measured_wrap(renderer,caption,note.get_fontproperties(),fig.bbox.width*.96))
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            bottom=max(.045,(note.get_window_extent(renderer).height+22)/fig.bbox.height)
            fig.tight_layout(rect=(.006,bottom,.994,.994),pad=1.05,h_pad=1.55,w_pad=1.6)
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
        gx,gy,remaining=collisions(fig,renderer)
        if not remaining:break
        if attempt<4:
            w,h=fig.get_size_inches();fig.set_size_inches(min(34,w*gx),min(28,h*gy),forward=True)
    if remaining:
        NOTES.append('Layout warning '+key+': '+', '.join(remaining))
        print('[LAYOUT WARNING]',key,', '.join(remaining),flush=True)
    note.set_in_layout(True)
    return note

def save(fig,key,caption):
    try:
        publication_layout(fig,key,caption)
        for ext in ('pdf','png'):fig.savefig(OUT/(key+'.'+ext),bbox_inches='tight',pad_inches=.18)
        FIGURES.append(dict(figure=key,caption=caption,pdf=key+'.pdf',png=key+'.png'))
        print('[FIGURE]',key,flush=True)
    finally:plt.close(fig)

def onoff(a,ms,ncol=2,loc='best',fontsize=14.0):
    if ms:
        a.legend(handles=[Line2D([0],[0],label=label(m),color=color(m),marker=marker(m),linewidth=2,markersize=6.5) for m in ms],ncol=ncol,loc=loc,fontsize=fontsize)
def boot(v,seed=919,nrep=1500):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if not len(v):return (np.nan,np.nan,np.nan,0)
    if len(v)==1:return (v[0],v[0],v[0],1)
    rng=np.random.default_rng(seed); ix=rng.integers(len(v),size=(nrep,len(v)));ci=np.quantile(v[ix].mean(1),[.025,.975])
    return float(v.mean()),float(ci[0]),float(ci[1]),len(v)
def match_key(d,extra=()):
    # Same data split/sample seed and actual size/feature domain when present. Device kept separate for runtime.
    cols=['dataset','seed','n_actual','n_features']+list(extra)
    return [c for c in cols if c in d and d[c].notna().all()]
def pivot(d,metric,group='method',ids=None):
    if d.empty or metric not in d or group not in d or 'dataset' not in d:return pd.DataFrame()
    if ids is None:ids=match_key(d)
    if 'dataset' not in ids:ids=['dataset']+ids
    z=d[ids+[group]].copy();z['value']=num(d,metric)
    return z.dropna(subset=['value']).groupby(ids+[group],dropna=False).value.mean().unstack(group)
def dataset_means(p):
    if p.empty:return p
    if isinstance(p.index,pd.MultiIndex):return p.groupby(level='dataset').mean()
    return p
def pairs(d,metric,ref,methods=None,group='method',logratio=False):
    p=pivot(d,metric,group)
    if p.empty or ref not in p:return pd.DataFrame()
    rows=[]
    for m in (methods or list(p.columns)):
        if m==ref or m not in p:continue
        z=p[[m,ref]].dropna()
        if logratio:z=z[(z[m]>0)&(z[ref]>0)];dlt=np.log2(z[m]/z[ref])
        else:dlt=z[m]-z[ref]
        ds=dlt.groupby(level='dataset').mean() if len(dlt) else pd.Series(dtype=float);mean,lo,hi,n=boot(ds)
        if n:
            pvalue=np.nan
            if n>=5:
                if np.allclose(ds,0,rtol=0,atol=1e-14):pvalue=1.
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore');pvalue=float(wilcoxon(ds,alternative='two-sided').pvalue)
            rows.append(dict(method=m,reference=ref,metric=metric,mean=mean,lo=lo,hi=hi,datasets=n,matched_runs=len(z),wins=int((ds>0).sum()),ties=int((ds==0).sum()),losses=int((ds<0).sum()),wilcoxon_p=pvalue))
    result=pd.DataFrame(rows)
    if not result.empty:
        result['holm_p']=np.nan;ps=result.wilcoxon_p.dropna().sort_values()
        if len(ps):result.loc[ps.index,'holm_p']=np.minimum(1,np.maximum.accumulate(ps.to_numpy()*np.arange(len(ps),0,-1)))
    return result
def forest(ax,d,metrics,ref,ms=None,key=None,group='method'):
    rows=[]
    for metric in metrics:
        p=pairs(d,metric,ref,ms,group)
        if not p.empty:rows.append(p)
    if not rows:empty(ax);return
    z=pd.concat(rows,ignore_index=True);order=[m for m in (ms or sorted(z.method.unique(),key=label)) if m in set(z.method)]
    if not order:empty(ax);return
    signs={S:'o',J:'D',MAE:'s','macro_f1':'o','nmi':'D','delta_spearman':'o'}
    for idx,metric in enumerate(metrics):
        q=z[z.metric==metric]
        for j,m in enumerate(order):
            h=q[q.method==m]
            if h.empty:continue
            r=h.iloc[0];y=j+(idx-(len(metrics)-1)/2)*.24
            ax.errorbar(r['mean'],y,xerr=[[max(0,r['mean']-r.lo)],[max(0,r.hi-r['mean'])]],fmt=signs.get(metric,'o'),color=color(m),markersize=7,capsize=3,elinewidth=1.8)
    texts=[]
    for m in order:
        ns=z[z.method==m].datasets.tolist();texts.append(label(m)+(f' ({min(ns)}–{max(ns)})' if len(set(ns))>1 else f' ({ns[0]})'))
    ax.set_yticks(range(len(order)),texts);ax.invert_yaxis();ax.axvline(0,color=BLACK,lw=1,ls='--');axis(ax,xlabel=f'Difference from {label(ref)}',grid='x')
    ax.legend(handles=[Line2D([0],[0],color=BLACK,marker=signs.get(v,'o'),ls='',label={S:'Spearman',J:'Jaccard',MAE:'MAE','delta_spearman':'Δ Spearman'}.get(v,v)) for v in metrics],loc='lower center',bbox_to_anchor=(.5,-.29),fontsize=12.6,ncol=2)
    if key:table(key,z)
def curve_data(d,x,metric,ms=None,group='method',matched=True,median=False):
    if d.empty or x not in d or metric not in d or group not in d:return pd.DataFrame()
    z=d.copy();z[x]=num(z,x);z=z.dropna(subset=[x]);ms=available(z,ms) if group=='method' else [m for m in (ms or sorted(z[group].dropna().unique())) if m in set(z[group])]
    rows=[]
    for v,g in z.groupby(x):
        p=pivot(g,metric,group)
        if p.empty:continue
        if matched:
            if not all(m in p for m in ms):continue
            pm=dataset_means(p[ms].dropna())
            for m in ms:
                vals=pm[m].dropna();a,l,h,n=boot(vals)
                if n:
                    # For a single dataset, between-dataset CI is undefined: show observed seed range.
                    matched_values=p[ms].dropna()[m]
                    if n==1:l,h=float(matched_values.min()),float(matched_values.max())
                    rows.append(dict(x=v,method=m,mean=a,lo=l,hi=h,datasets=n,matched_runs=len(matched_values),metric=metric,band='seed range' if n==1 else 'dataset bootstrap 95%'))
        else:
            for m in ms:
                if m not in p:continue
                vals=p[m].dropna()
                if not median:vals=dataset_means(vals.to_frame())[m];a,l,h,n=boot(vals)
                else:
                    a=float(vals.median());l=float(vals.quantile(.25));h=float(vals.quantile(.75));n=len(vals)
                if len(vals):rows.append(dict(x=v,method=m,mean=a,lo=l,hi=h,datasets=n,matched_runs=len(vals),metric=metric))
    return pd.DataFrame(rows)
def line(ax,z,ms=None,xlog=False,ylog=False,legend=True,counts=False,legend_ncol=2,shade=True):
    if z.empty:empty(ax);return
    ms=[m for m in (ms or z.method.unique()) if m in set(z.method)];drawn=[]
    for m in ms:
        q=z[z.method==m].sort_values('x');xx=q.x.to_numpy(float);yy=q['mean'].to_numpy(float);lo=q.lo.to_numpy(float);hi=q.hi.to_numpy(float)
        valid=np.isfinite(xx)&np.isfinite(yy)
        if xlog:valid&=xx>0
        if ylog:valid&=yy>0
        if not valid.any():continue
        ax.plot(xx[valid],yy[valid],color=color(m),marker=marker(m),ms=6.5,lw=2.3,label=label(m))
        if shade:
            lower=np.maximum(lo[valid],np.finfo(float).tiny) if ylog else lo[valid];ax.fill_between(xx[valid],lower,hi[valid],color=color(m),alpha=.12,lw=0)
        drawn.append(m)
    if not drawn:empty(ax,'No positive measurements' if ylog else 'No eligible measurements');return
    if xlog:ax.set_xscale('log');ax.xaxis.set_minor_formatter(NullFormatter())
    if ylog:ax.set_yscale('log');ax.yaxis.set_minor_formatter(NullFormatter())
    if counts:
        # Fixed positions: pairwise support is displayed per budget/condition.
        xx=sorted(z.x.unique());ns=z.groupby('x').datasets.min()
        if len(xx)<=8:
            ax.set_xticks(xx,[f'{v:g}\n(n={int(ns[v])})' for v in xx])
    elif xlog and len(z.x.unique())<=7:
        xx=sorted(z.x.unique());ax.set_xticks(xx,[f'{v:g}' for v in xx])
    if legend:ax.legend(ncol=legend_ncol,loc='best',fontsize=13.16)
def heat(ax,p,title,*,cmap=CMAP,norm=None,cbar=True,annot=False,fmt='.2f',xrot=35,ylabels=True):
    if p.empty:empty(ax);axis(ax,title,grid=None);return None
    a=p.to_numpy(float);im=ax.imshow(a,aspect='auto',cmap=cmap,norm=norm,interpolation='nearest')
    ax.set_xticks(range(len(p.columns)),list(p.columns),rotation=xrot,ha='right' if xrot else 'center');ax.set_yticks(range(len(p.index)),list(p.index) if ylabels else ['']*len(p.index))
    ax.tick_params(length=0);[sp.set_visible(False) for sp in ax.spines.values()]
    if annot:
        for i,j in np.ndindex(a.shape):
            if np.isfinite(a[i,j]):
                v=a[i,j]
                # Avoid printing a signed negative zero when the value rounds to zero.
                rendered=format(v,fmt)
                if rendered in ('-0.00','+0.00'):rendered='0.00'
                number_tag(ax,j,i,rendered,fontsize=12.6,ha='center',gid='clfs-cell')
    axis(ax,title,grid=None)
    if cbar:ax.figure.colorbar(im,ax=ax,fraction=.036,pad=.025)
    return im

# 01. Coverage: only counts aggregate across protocols.
def fig01():
    d=STORE.coverage.copy()
    if d.empty:raise RuntimeError('No experiment statuses found')
    d['theme']=d.stage.map(THEME).fillna('Other');p=d.groupby(['theme','status']).size().unstack(fill_value=0)
    states=['done','failed','skipped','pending','running'];p=p.reindex(columns=states,fill_value=0);p=p.loc[p.sum(1).sort_values().index]
    fig,ax=plt.subplots(1,2,figsize=(15,6.6),gridspec_kw={'width_ratios':[1.05,1]})
    total=p.sum(1);y=np.arange(len(p));ax[0].barh(y,total,color='#B9C4B3',alpha=.9);ax[0].set_xscale('log');ax[0].set_yticks(y,p.index)
    for j,t in enumerate(total):number_tag(ax[0],t*1.05,j,f'{t:,}',ha='left',fontsize=14.,gid='clfs-count')
    ax[0].set_xlim(max(1,total.min()*.65),total.max()*2.2);axis(ax[0],'A  Experimental coverage','Registered configurations',grid='x')
    left=np.zeros(len(p));palette=['#238A8D','#AE6B59','#B5A895','#D8D2C6','#C9A433']
    for st,c in zip(states,palette):
        v=100*p[st]/total;ax[1].barh(y,v,left=left,color=c,label=st.capitalize(),height=.70)
        for i,t in enumerate(v):
            if t>=7:number_tag(ax[1],left[i]+t/2,i,f'{t:.0f}%',fontsize=12.6,ha='center',gid='clfs-share')
        left+=v
    ax[1].set_yticks(y,['']*len(y));ax[1].set_xlim(0,100);ax[1].legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,-.21),fontsize=12.6);axis(ax[1],'B  Execution status','Share of registered configurations (%)',grid='x')
    table('01_execution_coverage',p.reset_index());s=d.copy();s['protocol']=s.stage.map(STUDY).fillna('Tuning');table('01_protocol_counts',s.groupby(['protocol','status']).size().rename('registered').reset_index())
    save(fig,'01_experimental_coverage','Counts from read-only queues when available; pending and capacity-limited configurations are retained. Smoke tests excluded by default.')

# 02. Large benchmark atlas; means only on seed-level valid observations; missing stays gray.
def fig02():
    d=get('E01');ms=available(d,['nystrom','anchor','knn','self_tuned_knn','clfs_fixed','clfs_uniform','clfs_random','clfs_nonnegative','clfs','bipartite_adapt','rep_knn_adapt','structural_adapt','gravity_adapt','dispersion_adapt'])
    fig,axs=plt.subplots(1,2,figsize=(18,10.0),sharey=True)
    ps=[]
    for metric in (S,J):
        p=pivot(keep(d,ms),metric);ps.append(dataset_means(p).reindex(columns=ms))
    if ps[0].empty and ps[1].empty:
        for a in axs:empty(a)
    else:
        base=ps[0] if not ps[0].empty else ps[1];order=base['nystrom'].sort_values(na_position='first').index if 'nystrom' in base else base.mean(1).sort_values().index
        for ax,p,met,title in zip(axs,ps,(S,J),('A  Ranking correlation','B  Top-20% overlap')):
            p=p.reindex(order);p.columns=[label(m) for m in p.columns];q=p.copy();q.index=[str(i+1) for i in range(len(q))]
            im=heat(ax,q,title,norm=Normalize(-1 if met==S else 0,1),cbar=True,xrot=60,ylabels=False)
            if im is not None:
                ticks=sorted(set([0,len(q)//4,len(q)//2,3*len(q)//4,len(q)-1]));ax.set_yticks(ticks,[str(i+1) for i in ticks])
                table('02_atlas_'+met,p.reset_index(names='dataset').assign(row_order=np.arange(1,len(p)+1)))
        axs[0].set_ylabel('Dataset index (ordered by Nyström Spearman)')
    save(fig,'02_benchmark_atlas','CC18 benchmark only. Each cell averages available seeds within a dataset; gray = no finite result. Dataset order and IDs in source tables; no cross-study pooling.')

# 03. Confirmatory forest: separate fixed / selected parameter protocols.
def fig03():
    panels=[(get('V31'),'A  Validation-selected positive factors'),(eqnum(get('V41'),'m',256),'B  Score-aware · 256 landmarks / rank 64'),(eqnum(get('V41'),'m',512),'C  Score-aware · 512 landmarks / rank 128'),(get('V51'),'D  Rank-aware · 512 landmarks / rank 128')]
    fig,axs=plt.subplots(2,2,figsize=(16,10.5))
    for j,((d,title),ax) in enumerate(zip(panels,axs.ravel())):
        ms=[m for m in available(d) if m not in ('exact_dense','exact_block','nystrom')];forest(ax,d,[S,J],'nystrom',ms,key=f'03_panel_{j+1}');ax.set_title(title,loc='left',pad=10)
    save(fig,'03_matched_ranking_effects','Matched dataset/seed/shape cases only; mean of within-dataset differences with dataset bootstrap 95% intervals. Numbers in parentheses: matched datasets, not runs.')

# 04. Multi-objective frontier, on common support only.
def frontier_points(d,methods):
    cols=[J,MAE,'runtime_method','stored_graph_bytes'];d=keep(d,methods).copy()
    if d.empty or any(c not in d for c in cols) or len(methods)<2:return pd.DataFrame()
    d['bytes_per_sample']=num(d,'stored_graph_bytes')/num(d,'n_actual');cols=[J,MAE,'runtime_method','bytes_per_sample'];pp=[pivot(d,c) for c in cols]
    if any(p.empty or not all(m in p for m in methods) for p in pp):return pd.DataFrame()
    idx=pp[0][methods].dropna().index
    for p in pp[1:]:idx=idx.intersection(p[methods].dropna().index)
    if not len(idx):return pd.DataFrame()
    rows=[]
    for m in methods:
        v={c:float(dataset_means(p.loc[idx,[m]])[m].mean()) for p,c in zip(pp,cols)}
        rows.append(dict(method=m,**v,datasets=len(dataset_means(pp[0].loc[idx,methods])),matched_runs=len(idx)))
    return pd.DataFrame(rows)
def fig04():
    fig,axs=plt.subplots(2,2,figsize=(14.5,9.7))
    for i,(d,title) in enumerate([(eqnum(get('V41'),'m',512),'Score-aware confirmation'),(get('V51'),'Rank-aware confirmation')]):
        methods=available(d,[*CORE,'v3_full','v4_ungated']);z=frontier_points(d,methods)
        table(f'04_frontier_{i+1}',z)
        for j,(x,lab) in enumerate([('bytes_per_sample','Stored graph (bytes/sample)'),('runtime_method','Method time (s)')]):
            ax=axs[i,j];axis(ax,('ABCD'[2*i+j]+'  '+title),lab,'Top-20% Jaccard',grid='both')
            if z.empty:empty(ax);continue
            for _,r in z.iterrows():ax.scatter(r[x],r[J],s=85,marker=marker(r.method),color=color(r.method),edgecolor=BLACK,linewidth=.45,zorder=3)
            z=z.sort_values(x);best=-np.inf;front=[]
            for _,r in z.iterrows():
                if r[J]>best:front.append(r);best=r[J]
            if len(front)>1:ax.plot([r[x] for r in front],[r[J] for r in front],color=BLACK,lw=1.15,ls='--',alpha=.65)
            if (z[x]>0).all() and z[x].max()/z[x].min()>1.6:ax.set_xscale('log');ax.xaxis.set_minor_formatter(NullFormatter())
            else:ax.xaxis.set_major_locator(MaxNLocator(5))
            onoff(ax,list(z.method),ncol=2,loc='lower right',fontsize=12.6);ax.set_title(ax.get_title(loc='left')+f' (n={z.datasets.iloc[0]})',loc='left')
    save(fig,'04_accuracy_resource_frontier','Each point is a dataset-balanced mean over common successful cases with all displayed metrics. Dashed line = non-dominated frontier of the plotted means, not a significance claim.')

# 05. Representative selection, relative to random.
def fig05():
    d=get('E02');lc=get('E02','landmark_coverage');fig,axs=plt.subplots(1,2,figsize=(14,5.4));order=['lloyd_random','lloyd_plus','kmeans++','farthest','probcover_adapt','fermat_cover_adapt']
    forest(axs[0],d,[S,J],'random',order,key='05_landmark_quality',group='strategy');axs[0].set_title('A  Fidelity relative to random landmarks',loc='left')
    ax=axs[1];axis(ax,'B  Worst-class representative distance', 'Log₂ ratio to random',grid='x')
    if not lc.empty and 'q90_nearest_distance' in lc and 'strategy' in lc:
        ids=[c for c in match_key(lc)+['strategy'] if c in lc];q=lc[ids].copy();q['distance']=num(lc,'q90_nearest_distance');q=q.groupby(ids,dropna=False).distance.max().reset_index()
        p=pairs(q,'distance','random',order,group='strategy',logratio=True);table('05_worst_class_distance',p)
        if not p.empty:
            for j,r in p.reset_index(drop=True).iterrows():ax.errorbar(r['mean'],j,xerr=[[r['mean']-r.lo],[r.hi-r['mean']]],fmt='o',color=color(r.method),capsize=3)
            ax.set_yticks(range(len(p)),[label(m) for m in p.method]);ax.invert_yaxis();ax.axvline(0,ls='--',color=BLACK,lw=1)
        else:empty(ax)
    else:empty(ax,'Class coverage records not available')
    save(fig,'05_landmark_selection','Matched seeds/datasets; the coverage measure uses the largest class-specific 90th-percentile nearest-landmark distance in each run, not class labels for selection.')

# 06. Graph ablation and score-aware refinement.
def fig06():
    fig,axs=plt.subplots(1,2,figsize=(15,6.0))
    d=get('E03');forest(axs[0],d,[S,J],'clfs_fixed',['anchor','anchor_adaptive','clfs_random','clfs_uniform','clfs_global','clfs_nonnegative','clfs'],key='06_graph_ablation');axs[0].set_title('A  Graph components vs fixed sparse projection',loc='left')
    d=get('V32');ax=axs[1]
    if not d.empty:
        d=d.copy();p=d.get('policy',pd.Series('',index=d.index)).fillna('sensitivity');g=boolcol(d,'gated')
        d['variant']=np.where(d.method=='v3_nmf','probe_fixed',np.where(p=='random','probe_random',np.where(p=='distance','probe_distance',np.where(g,'probe_sensitivity','probe_ungated'))))
        forest(ax,d,[S,J],'probe_fixed',['probe_random','probe_distance','probe_ungated','probe_sensitivity'],key='06_probe_ablation',group='variant')
    else:empty(ax)
    ax.set_title('B  Probe-gated refinement vs fixed factorization',loc='left')
    save(fig,'06_graph_component_ablation','Separate graph and probe-refinement studies. Reference is the corresponding fixed graph; all deltas use common dataset/seed cases.')

# 07. Refinement trajectories and paired before/after scores.
def fig07():
    fig,axs=plt.subplots(1,3,figsize=(16.5,5.1));tr=get('E12','trajectories');ax=axs[0];axis(ax,'A  Edge refinement trajectory','Mean sample–landmark connections','Spearman')
    if not tr.empty and 'refinement' in tr:
        tr=tr.copy();tr['width']=num(tr,'mean_width').round(1) if 'mean_width' in tr else (num(tr,'nnz')/num(tr,'n_actual')).round(1)
        z=curve_data(tr,'width',S,['random','distance','residual','sensitivity'],'refinement',matched=True);line(ax,z,legend=True);table('07_refinement_trajectory',z)
    else:empty(ax)
    d=get('V51');d=keep(d,['v4_score','v5_rank']);ax=axs[1];axis(ax,'B  Feature order after optimization','Initial top-20% Jaccard','Final top-20% Jaccard',grid='both')
    if not d.empty and 'initial_jaccard' in d:
        for m,g in d.groupby('method'):
            q=g.assign(x=num(g,'initial_jaccard'),y=num(g,J)).groupby('dataset')[['x','y']].mean().dropna();ax.scatter(q.x,q.y,color=color(m),marker=marker(m),s=54,alpha=.8,label=label(m),edgecolors=BLACK,lw=.35)
            table('07_initial_final_'+label(m).lower().replace('-','_'),q.reset_index())
        ax.plot([0,1],[0,1],ls='--',color=BLACK,lw=1);ax.set(xlim=(0,1.02),ylim=(0,1.02));ax.legend()
    else:empty(ax)
    ax=axs[2];axis(ax,'C  Optimization audit','Initial independent audit MSE','Final independent audit MSE',grid='both')
    # The rank-aware objective differs from the score-only MSE; compare each to itself, ratio normalizes units.
    if not d.empty and 'score_audit_initial' in d:
        vals=[]
        for m,g in d.groupby('method'):
            xfield,yfield=('mse_audit_initial','mse_audit_final') if m=='v5_rank' else ('score_audit_initial','score_audit_final')
            q=g.assign(x=num(g,xfield),y=num(g,yfield)).groupby('dataset')[['x','y']].mean().dropna();q=q[(q.x>0)&(q.y>0)]
            ax.scatter(q.x,q.y,color=color(m),marker=marker(m),s=48,alpha=.8,label=label(m));vals.extend(q.to_numpy().ravel());table('07_audit_'+label(m).lower().replace('-','_'),q.reset_index())
        if vals:
            lo,hi=min(vals)*.7,max(vals)*1.5;ax.plot([lo,hi],[lo,hi],ls='--',lw=1,color=BLACK);ax.set(xscale='log',yscale='log',xlim=(lo,hi),ylim=(lo,hi));ax.legend()
        else:empty(ax)
    else:empty(ax)
    save(fig,'07_refinement_and_optimization','Trajectory uses matched cases at a given connection count. Scatter points are dataset means. Audit MSE is interpreted relative to the diagonal, not as a cross-method comparison.')

# 08. One-at-a-time parameter sensitivity.
def fig08():
    d=get('E11');fig,axs=plt.subplots(2,3,figsize=(16,8.5));pars=[('landmarks','Landmarks',256),('rank','Spectral rank',64),('k0','Initial connections',8),('kmax','Maximum connections',20),('bandwidth_multiplier','Bandwidth multiplier',1),('tolerance','Refinement tolerance',.005)]
    for i,((p,title,default),ax) in enumerate(zip(pars,axs.ravel())):
        q=val(d,'parameter',p).copy();axis(ax,f'{chr(65+i)}  {title}',title,'Agreement')
        if q.empty:empty(ax);continue
        q['value']=num(q,'parameter_value')
        a=curve_data(q,'value',S);b=curve_data(q,'value',J)
        if a.empty or b.empty:empty(ax);continue
        for z,met,c,mk in [(a,'Spearman','#3F4A85','o'),(b,'Top-20% Jaccard','#21918C','D')]:
            z=z.sort_values('x');ax.plot(z.x,z['mean'],marker=mk,color=c,lw=2,label=met);ax.fill_between(z.x.to_numpy(float),z.lo.to_numpy(float),z.hi.to_numpy(float),color=c,alpha=.14)
        ax.axvline(default,color=BLACK,ls='--',alpha=.7,lw=1);ax.set_xscale('log');ax.xaxis.set_minor_formatter(NullFormatter());xx=sorted(a.x.unique());ax.set_xticks(xx,[f'{v:g}' for v in xx]);ax.legend(fontsize=12.6);table(f'08_{p}',pd.concat([a,b]))
    save(fig,'08_parameter_sensitivity','One-at-a-time sweep of the sensitivity-refined projection. Dashed lines are the nominal defaults. Dataset-balanced means and 95% bootstrap bands; no post-hoc optimal configuration selection.')

# 09. Joint rank/landmark grid, bandwidth and allocation tuning (separate panels).
def fig09():
    fig,axs=plt.subplots(2,2,figsize=(13,9.5));d=val(get('E11'),'parameter','joint_m_q').copy()
    for i,metric in enumerate((S,J)):
        ax=axs[0,i]
        if not d.empty:
            t=d.assign(value=num(d,metric));g=t.groupby(['dataset','landmarks','rank']).value.mean().groupby(['landmarks','rank']).mean().unstack('rank')
            g=g.sort_index().sort_index(axis=1);table('09_joint_'+metric,g.reset_index());heat(ax,g,('AB'[i]+'  Joint landmark / rank · '+('Spearman' if i==0 else 'Jaccard')),norm=Normalize(0,1),annot=True,xrot=0);ax.set(xlabel='Spectral rank',ylabel='Landmarks')
        else:empty(ax)
    ax=axs[1,0];d=get('V39');axis(ax,'C  Target kernel bandwidth','Bandwidth multiplier','Top-20% Jaccard')
    z=curve_data(d,'target_bandwidth',J,['nystrom','v3_nmf','v3_adaptive']);line(ax,z,xlog=True);table('09_bandwidth',z)
    ax=axs[1,1];d=get('TUNE',source='V4')
    if not d.empty and 'budget_policy' in d:
        p=d.assign(value=num(d,J)).groupby(['dataset','budget_per_row','budget_policy']).value.mean().groupby(['budget_per_row','budget_policy']).mean().unstack()
        p=p.sort_index().sort_index(axis=1);p.columns=[{0:'128 / 25%',1:'256 / 50%',2:'512 / 25%',3:'512 / 75%'}.get(int(c),str(c)) for c in p.columns];table('09_allocation_tuning',p.reset_index());heat(ax,p,'D  Allocation selection (tuning data)',norm=Normalize(0,1),annot=True,xrot=20);ax.set(xlabel='Landmarks / rank storage share',ylabel='Bytes per sample')
    else:empty(ax)
    save(fig,'09_joint_design_and_bandwidth','Joint grid, kernel sensitivity and allocation tuning are separate experiments. The tuning panel is explicitly not confirmation evidence; invalid rank/landmark cells remain blank.')

# 10. Equal budget comparison; failed/over-budget jobs cannot contribute to fidelity.
def fig10():
    panels=[('V43','Score-aware',['nystrom','v3_nmf','v4_score']),('V52','Rank-aware',['nystrom','nys_diag','nys_cone','v4_score','v5_rank','v5_hybrid','v5_adaptive'])]
    if not get('V38').empty:panels.insert(0,('V38','Positive factors · 2,500 samples',['nystrom','v3_nmf','v3_adaptive']))
    fig,axs=plt.subplots(len(panels),2,figsize=(15,4.75*len(panels)),squeeze=False)
    for i,(stage,title,ms) in enumerate(panels):
        d=get(stage)
        if stage=='V38':d=eqnum(d,'n_actual',2500)
        if 'within_budget' in d:d=d[boolcol(d,'within_budget')]
        for j,(metric,yl) in enumerate([(J,'Top-20% Jaccard'),(MAE,'Score MAE')]):
            ax=axs[i,j];axis(ax,chr(65+2*i+j)+'  '+title,'Storage cap (bytes/sample)',yl)
            z=curve_data(d,'budget_per_row',metric,ms);line(ax,z,xlog=True,counts=True,legend_ncol=2);table(f'10_budget_{i}_{metric}',z)
    save(fig,'10_equal_storage_tradeoffs','Only budget-compliant successful runs. Common dataset/seed/shape support within each budget and protocol; n is the number of matched datasets. Budget is a representation cap, not peak memory.')

# 11. Runtime growth. References can stop at their declared work caps.
def select_device(d):
    if d.empty or 'device' not in d:return d,'unspecified'
    c=d.device.value_counts();dev='cuda' if 'cuda' in c else c.index[0]
    return val(d,'device',dev),str(dev).upper()
def compact_tick(x,pos=None):
    return f'{x/1e6:g}m' if x>=1e6 else f'{x/1e3:g}k' if x>=1000 else f'{x:g}'
def fig11():
    panels=[('E06','broad',['exact_dense','exact_block','nystrom','anchor','clfs','clfs_nonnegative','bipartite_adapt']),('V46','score-aware',['nystrom','v3_nmf','v4_score'])]
    if not get('V37').empty:panels.insert(1,('V37','positive factors',['nystrom','v3_nmf','v3_adaptive']))
    fig,axs=plt.subplots(len(panels),3,figsize=(18,4.9*len(panels)),squeeze=False)
    for i,(stage,title,ms) in enumerate(panels):
        for j,ds in enumerate(['554','covertype','rcv1']):
            ax=axs[i,j];d,dev=select_device(val(get(stage),'dataset',ds));axis(ax,chr(65+3*i+j)+'  '+name_ds(ds)+' · '+dev+' · '+title,'Samples','Method time (s)',grid='both')
            z=curve_data(d,'n_actual','runtime_method',ms,matched=False,median=True);line(ax,z,xlog=True,ylog=True);ax.xaxis.set_major_formatter(FuncFormatter(compact_tick));table(f'11_scaling_{i}_{ds}',z)
    save(fig,'11_runtime_scaling','Observed medians and interquartile ranges on each dataset/device; no extrapolation or matching across hardware. Dense/blocked references end at measured feasible sizes.')

# 12. Actual full-data resource profiles, rather than a pooled average across sizes.
def fig12():
    fig,axs=plt.subplots(2,2,figsize=(15,9.4));d=get('V56');ms=available(d,['nystrom','nys_diag','nys_cone','v4_score','v5_hybrid'])
    rows=[]
    if not d.empty:
        for ds,h in d.groupby('dataset'):
            h,dev=select_device(h);n=num(h,'n_actual').max();h=eqnum(h,'n_actual',n)
            for m,g in h.groupby('method'):
                for metric in ('runtime_method','stored_graph_bytes','peak_rss_bytes','peak_vram_bytes'):
                    vv=num(g,metric).dropna()
                    if metric=='peak_vram_bytes' and dev=='CPU':continue
                    if metric.endswith('bytes'):vv=vv/1048576
                    if len(vv):rows.append(dict(dataset=ds,n=n,device=dev,method=m,metric=metric,median=vv.median(),lo=vv.quantile(.25),hi=vv.quantile(.75),runs=len(vv)))
    z=pd.DataFrame(rows);table('12_full_data_resources',z)
    for i,(metric,xt) in enumerate([('runtime_method','Method time (s)'),('stored_graph_bytes','Stored graph (MiB)'),('peak_rss_bytes','Peak process RSS (MiB)'),('peak_vram_bytes','Peak allocated VRAM (MiB)')]):
        ax=axs.ravel()[i];axis(ax,chr(65+i)+'  '+xt,xt,grid='x')
        if z.empty:empty(ax);continue
        p=z[z.metric==metric];units=z[['dataset','n','device']].drop_duplicates().sort_values('n');yt=[f'{name_ds(r.dataset)}\n{int(r.n):,} · {r.device}' for r in units.itertuples()]
        if p.empty:empty(ax,'No recorded accelerator measurement');continue
        for j,r in enumerate(units.itertuples()):
            h=p[p.dataset==r.dataset]
            for k,m in enumerate(ms):
                q=h[h.method==m]
                if q.empty:continue
                a=q.iloc[0];ax.errorbar(a['median'],j+(k-(len(ms)-1)/2)*.13,xerr=[[max(0,a['median']-a.lo)],[max(0,a.hi-a['median'])]],fmt=marker(m),color=color(m),markersize=7,capsize=2)
        ax.set_yticks(range(len(yt)),yt);ax.invert_yaxis()
        if (p.lo>0).all() and p.hi.max()/p.lo.min()>1.6:ax.set_xscale('log');ax.xaxis.set_minor_formatter(NullFormatter())
        else:ax.xaxis.set_major_locator(MaxNLocator(5))
        onoff(ax,available(p,ms),ncol=2,fontsize=12.6)
    save(fig,'12_full_dataset_resources','Largest completed full-data cases, kept separate by dataset/device. Markers = median, bars = IQR across seeds. Missing or CPU-only VRAM is not interpreted as zero; storage and peak memory are different metrics.')

def absent(d,*cols):
    for c in cols:
        if c in d:d=d[d[c].isna() | d[c].astype(str).isin(['None','nan','False',''])]
    return d
def synthetic(d):return val(d,'dataset','synthetic')
def primary_dim(stage):
    d=absent(synthetic(get(stage)),'geometry','noise','imbalance')
    return eqnum(d,'n',1500)
# 13. High dimensionality (four controlled settings).
def fig13():
    fig,axs=plt.subplots(2,3,figsize=(17,9.5))
    panels=[(val(get('E07'),'geometry','classification'),'Classification geometry','n_features',['exact_block','nystrom','anchor','clfs']),
            (val(get('E07'),'geometry','blobs'),'Gaussian blobs','n_features',['exact_block','nystrom','anchor','clfs']),
            (primary_dim('V36'),'Positive-factor stress test','d',['nystrom','v2_nonnegative','v3_nmf','v3_adaptive']),
            (primary_dim('V45'),'Score-aware stress test','d',['nystrom','v3_nmf','v4_score']),
            (primary_dim('V55'),'Rank-aware high-dimensional test','d',['nystrom','nys_cone','v4_score','v5_rank','v5_hybrid']),
            (primary_dim('V55'),'Rank-aware score error','d',['nystrom','nys_cone','v4_score','v5_rank','v5_hybrid'])]
    for i,(d,title,x,ms) in enumerate(panels):
        ax=axs.ravel()[i];metric=MAE if i==5 else J;axis(ax,chr(65+i)+'  '+title,'Feature dimension','Score MAE' if i==5 else 'Top-20% Jaccard')
        z=curve_data(d,x,metric,ms);line(ax,z,xlog=True);table(f'13_dimensionality_{i}',z)
    save(fig,'13_high_dimensional_robustness','Different synthetic designs are not pooled. All shown methods share matched successful seeds at each dimension. Single synthetic dataset: shading shows the observed seed range.')

# 14. Noise response relative to both perturbed and clean reference.
def fig14():
    fig,axs=plt.subplots(2,4,figsize=(19,9.1))
    for i,noise in enumerate(['gaussian','irrelevant']):
        for j,(stage,met,txt,ms) in enumerate([('E08',S,'Perturbed reference',['exact_block','nystrom','anchor','clfs']),('E08','clean_agreement_spearman','Clean reference',['exact_block','nystrom','anchor','clfs']),('V36','clean_spearman','Positive factors, clean',['nystrom','v2_nonnegative','v3_nmf','v3_adaptive']),
                  (('V45' if i==0 else 'V36'),S,('Score-aware, perturbed' if i==0 else 'Positive factors, perturbed'),(['nystrom','v3_nmf','v4_score'] if i==0 else ['nystrom','v2_nonnegative','v3_nmf','v3_adaptive']))]):
            ax=axs[i,j];d=val(get(stage),'noise',noise);axis(ax,chr(65+i*4+j)+'  '+noise.capitalize()+' · '+txt,'Noise level','Spearman')
            z=curve_data(d,'noise_level',met,ms);line(ax,z);table(f'14_noise_{i}_{j}',z)
    save(fig,'14_noise_and_clean_reference','The perturbed-reference metric measures graph fidelity after corruption; the clean-reference metric measures preservation of the original ordering. Common cases within each noise level and protocol; bands = dataset-bootstrap intervals, or seed range for one dataset.')

# 15. Non-Euclidean and irregular geometry; compare within each generating process.
def fig15():
    fig,axs=plt.subplots(3,3,figsize=(16,12))
    for i,(stage,ms) in enumerate([('E10',['exact_block','anchor','clfs']),('V36',['nystrom','v2_nonnegative','v3_nmf','v3_adaptive'])]):
        for j,geometry in enumerate(['density','moons','anisotropic','outliers']):
            ax=axs.ravel()[4*i+j];d=val(get(stage),'geometry',geometry);axis(ax,f'{chr(65+4*i+j)}  {geometry.capitalize()}'+(' · broad' if i==0 else ' · positive'),'Severity','Top-20% Jaccard')
            z=curve_data(d,'severity',J,ms);line(ax,z,legend_ncol=1);table(f'15_geometry_{i}_{geometry}',z)
    ax=axs.ravel()[8];axis(ax,'I  Outliers · score-aware','Severity','Top-20% Jaccard');z=curve_data(val(get('V45'),'geometry','outliers'),'severity',J,['nystrom','v3_nmf','v4_score']);line(ax,z);table('15_geometry_score_outliers',z)
    save(fig,'15_irregular_geometry','Four separately controlled geometries and score-aware outlier confirmation. Broad, positive-factor and score-aware protocols are separate. Lines summarize matched synthetic seeds; shading = observed seed range.')

# 16. Downstream utility relative to exact LS at the same selected-feature fraction.
def fig16():
    fig,axs=plt.subplots(2,2,figsize=(17,11));frames=[]
    protocols=[('E05','Broad feature selection'),('V35','Positive factors'),('V44','Score-aware'),('V54','Rank-aware')]
    for stage,title in protocols:
        d=get(stage,'downstream');rows=[]
        if not d.empty:
            d=d[d.dataset!='rcv1']
            for (clf,f),g in d.groupby(['classifier','fraction']):
                if clf not in ('logistic','random_forest','knn5') or f>=1:continue
                p=pairs(g,'macro_f1','exact_block')
                if not p.empty:
                    p['classifier']=clf;p['fraction']=f;rows.append(p)
        frames.append(pd.concat(rows,ignore_index=True) if rows else pd.DataFrame())
    finite=[abs(v) for z in frames if not z.empty for v in z['mean']];bound=max(.01,max(finite,default=.01))
    for i,((stage,title),z,ax) in enumerate(zip(protocols,frames,axs.ravel())):
        table(f'16_downstream_{i}',z)
        if z.empty:empty(ax);axis(ax,chr(65+i)+'  '+title);continue
        z=z.copy();z['method_name']=z.method.map(label);z['cell']=z.classifier.map(label)+'\n'+(100*z.fraction).round().astype(int).astype(str)+'%'
        order=[label(c)+'\n'+str(f)+'%' for c in ('logistic','random_forest','knn5') for f in (10,25,50,75)]
        p=z.pivot_table(index='method_name',columns='cell',values='mean').reindex(columns=order)
        heat(ax,p,chr(65+i)+'  '+title,cmap=DIV,norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),annot=True,fmt='+.2f',xrot=0)
        ax.tick_params(axis='x',labelsize=12.6)
    save(fig,'16_downstream_classifier_effects','Mean paired macro-F1 difference from exact LS using identical train/test seeds and feature fractions. Positive = higher F1. Gray = unavailable comparison. Each protocol remains separate.')

# 17. Clustering quality and sparse multilabel classification.
def fig17():
    fig,axs=plt.subplots(2,2,figsize=(15,9.6))
    for i,(stage,ms) in enumerate([('E05',['exact_block','nystrom','anchor','clfs','variance']),('V54',['exact_block','nystrom','v4_score','v5_rank','v5_hybrid'])]):
        ax=axs[0,i];d=val(get(stage,'downstream'),'classifier','kmeans')
        if 'dataset' in d:d=d[d.dataset!='rcv1']
        axis(ax,chr(65+i)+'  '+('Broad clustering' if i==0 else 'Rank-aware clustering'),'Selected feature fraction','Held-out NMI')
        z=curve_data(d,'fraction','nmi',ms);line(ax,z);table(f'17_cluster_{i}',z)
        if not z.empty and 'all' in available(d):
            # Match full-feature reference to the complete cases of the largest subset fraction.
            last=z.x.max();q=pivot(eqnum(d,'fraction',last),'nmi');r=pivot(eqnum(d,'fraction',1),'nmi')
            meth=available(d,ms)
            if 'all' in r and all(m in q for m in meth):
                idx=q[meth].dropna().index.intersection(r['all'].dropna().index)
                if len(idx):
                    a,lo,hi,n=boot(dataset_means(r.loc[idx,['all']])['all']);ax.errorbar(1,a,yerr=[[a-lo],[hi-a]],fmt='X',color=color('all'),capsize=3,label='All features');ax.legend(fontsize=12.6,ncol=2);table(f'17_cluster_full_{i}',pd.DataFrame([dict(x=1,method='all',mean=a,lo=lo,hi=hi,datasets=n)]))
        if not z.empty:ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{100*x:g}%'))
    for i,(stage,ms) in enumerate([('V35',['variance','nystrom','v2_nonnegative','v3_nmf','v3_adaptive']),('V44',['nystrom','v3_nmf','v4_score'])]):
        ax=axs[1,i];d=val(get(stage,'downstream'),'dataset','rcv1')
        axis(ax,chr(67+i)+'  RCV1 · '+('positive factors' if i==0 else 'score-aware'),'Selected feature fraction','Held-out micro-F1')
        z=curve_data(d,'fraction','micro_f1',ms);line(ax,z);table(f'17_rcv1_{i}',z)
        if not z.empty:ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{100*x:g}%'))
    save(fig,'17_clustering_and_multilabel','K-means NMI and RCV1 chronological multilabel micro-F1 are distinct downstream tasks. Matching is within protocol/fraction; RCV1 sample budgets differ between protocols. Full-feature point is matched to the largest subset fraction. For RCV1, shading is the seed range.')

# 18. Minority-class utility, not merely feature agreement.
def fig18():
    fig,axs=plt.subplots(2,4,figsize=(19,8.8))
    a=get('E09','downstream')
    if 'dataset' in a:a=a[~a.dataset.isin(['synthetic','covertype'])]
    panels=[(a,'Real binary',['exact_block','nystrom','anchor','clfs']),(synthetic(get('V36','downstream')),'Synthetic positive',['nystrom','v2_nonnegative','v3_nmf','v3_adaptive']),
            (synthetic(get('V45','downstream')),'Synthetic score-aware',['nystrom','v3_nmf','v4_score']),(synthetic(get('V55','downstream')),'Synthetic rank-aware',['nystrom','nys_cone','v4_score','v5_rank','v5_hybrid'])]
    for j,(d,title,ms) in enumerate(panels):
        d=eqnum(val(d,'classifier','random_forest'),'fraction',.25)
        for i,(metric,yl) in enumerate([('minority_recall','Minority recall'),('balanced_accuracy','Balanced accuracy')]):
            ax=axs[i,j];axis(ax,chr(65+i*4+j)+'  '+title,'Majority/minority ratio',yl)
            z=curve_data(d,'imbalance',metric,ms);line(ax,z,xlog=True,legend_ncol=1);table(f'18_imbalance_{i}_{j}',z)
    save(fig,'18_minority_class_utility','Random forest on a held-out partition using 25% of features. Each class ratio is matched separately; real and synthetic protocols are never pooled. Single-dataset bands = seed range; one measured ratio is displayed as points.')

# 19. Operator bounds vs empirical proxies; audit exact reference implementation.
def fig19():
    fig,axs=plt.subplots(2,2,figsize=(14.5,10));d=get('E04','certificates')
    for i,(kind,ttl) in enumerate([('analytical_anchor_radius_bound','Analytical radius bound'),('reference_subspace_numeric','Reference-dependent numeric bound')]):
        ax=axs[0,i];axis(ax,chr(65+i)+'  '+ttl,'Relative Laplacian bound','Relative degree bound',grid='both');q=val(d,'kind',kind)
        if q.empty:empty(ax);continue
        q=q.assign(el=num(q,'epsilon_L'),ed=num(q,'epsilon_D')).dropna(subset=['el','ed'])
        if q.empty:empty(ax);continue
        for m,g in q.groupby('method'):
            ax.scatter(g.el,g.ed,s=28,color=color(m),alpha=.55,marker=marker(m),label=label(m))
        ax.axvline(1,ls='--',color=BLACK,lw=1);ax.axhline(1,ls='--',color=BLACK,lw=1);ax.set_xscale('symlog',linthresh=.01);ax.set_yscale('symlog',linthresh=.01);ax.legend(fontsize=12.6)
        table(f'19_bounds_{i}',q[['dataset','method','el','ed']+[c for c in ('applicable','requires_reference','n_actual','seed') if c in q]])
    ax=axs[1,0];axis(ax,'C  Local stability is not a worst-case bound','Successive score difference','True absolute score error',grid='both');q=get('E04','proxy')
    if not q.empty:
        t=pd.DataFrame({'proxy':num(q,'proxy'),'true_error':num(q,'true_error')}).dropna();t=t[(t.proxy>=0)&(t.true_error>=0)]
        if len(t):
            eps=1e-14;x=np.log10(t.proxy.clip(lower=eps));y=np.log10(t.true_error.clip(lower=eps));h=ax.hexbin(x,y,gridsize=35,bins='log',mincnt=1,cmap=CMAP);lo=min(x.min(),y.min());hi=max(x.max(),y.max());ax.plot([lo,hi],[lo,hi],ls='--',color=BLACK,lw=1);ax.xaxis.set_major_formatter(FuncFormatter(lambda u,p:f'$10^{{{u:g}}}$'));ax.yaxis.set_major_formatter(FuncFormatter(lambda u,p:f'$10^{{{u:g}}}$'));fig.colorbar(h,ax=ax,label='Feature observations');table('19_proxy_calibration',t)
        else:empty(ax)
    else:empty(ax)
    ax=axs[1,1];axis(ax,'D  Exact-reference numerical audit','Maximum absolute score difference',grid='x');d=get('V34')
    if not d.empty:
        rows=[]
        for i,m in enumerate(available(d)):
            q=num(keep(d,[m]),'exact_reference_max_abs').dropna().to_numpy(float)
            if not len(q):continue
            ax.scatter(q,np.full(len(q),i),s=37,marker=marker(m),alpha=.45,color=color(m));rows.append((i,m))
        if rows:ax.set_yticks([i for i,m in rows],[label(m) for i,m in rows]);ax.set_xscale('symlog',linthresh=1e-14);ax.invert_yaxis();table('19_reference_audit',d[[c for c in ('dataset','seed','method','exact_reference_max_abs') if c in d]])
        else:empty(ax)
    else:empty(ax)
    save(fig,'19_bounds_proxies_reference_audit','Dashed lines at one mark the relative-bound applicability threshold; both conditions must hold. Proxy scatter is descriptive (feature observations are dependent), with zeros shown at 10⁻¹⁴. Exact-reference audits are numerical, not interval arithmetic.')

# 20. Actual measured pair fraction for each requested checkpoint. No inference of guarantee from empirical coverage.
def cert_lines(d,metric,grp='method',ms=None):
    if d.empty or any(c not in d for c in (metric,'cert_fraction','cert_exact_fraction',grp)):return pd.DataFrame()
    t=d.copy();t['v']=num(t,metric);t['actual']=num(t,'cert_exact_fraction');t['nominal']=num(t,'cert_fraction')
    t=t.dropna(subset=['v','actual','nominal']);rows=[]
    for (m,f),g in t.groupby([grp,'nominal']):
        if ms is not None and m not in ms:continue
        a=g.groupby('dataset')[['v','actual']].mean();mean,lo,hi,n=boot(a.v)
        if n:rows.append(dict(method=m,x=100*a.actual.mean(),nominal=f,mean=mean,lo=lo,hi=hi,datasets=n,matched_runs=len(g),metric=metric))
    return pd.DataFrame(rows)
def gaplong(d,metric):
    rows=[]
    for m,short in [('v5_rank','rank'),('v5_hybrid','hybrid')]:
        q=keep(d,[m])
        if q.empty:continue
        for typ in ('independent','gap'):
            z=q.copy();z['curve']=typ+'_'+short;z['value']=num(z,typ+'_'+metric);rows.append(z)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
def fig20():
    fig,axs=plt.subplots(2,3,figsize=(17,9.4))
    d=eqnum(get('V33'),'n',1000);c=eqnum(get('V42','certificate_history'),'n',1500);g=get('V53','certificate_history');small=eqnum(g,'n',1500);large=eqnum(g,'n',10000)
    panels=[(d,'cert_top_0.2','method','Static intervals','Complete top-20% certified'),(c,'decision_fraction_0.2','cert_kind','Adaptive bounds and sampling','Fraction of feature decisions'),(c,'cert_top_0.2','cert_kind','Adaptive bounds and sampling','Complete top-20% certified'),
            (gaplong(small,'decision_fraction'),'value','curve','Paired difference intervals','Fraction of feature decisions'),(gaplong(small,'cert_top20'),'value','curve','Paired difference intervals','Complete top-20% certified'),(gaplong(large,'decision_fraction'),'value','curve','Large feasibility (10,000 samples)','Fraction of feature decisions')]
    for i,(q,met,grp,ttl,yl) in enumerate(panels):
        ax=axs.ravel()[i];axis(ax,chr(65+i)+'  '+ttl,'Evaluated pairs (%)',yl)
        z=cert_lines(q,met,grp);line(ax,z,legend_ncol=1);ax.set_ylim(-.03,1.04);table(f'20_certification_{i}',z)
    save(fig,'20_certification_budget_and_abstention','Actual evaluated pair fraction, averaged by requested checkpoint; no assumption that bounds are always decisive. Hierarchical/static numerical bounds and nominal 95% sampling intervals are different guarantees; large feasibility does not validate coverage.')

def main():
    global ROOT,OUT,TABLES,STORE,PROFILE
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/home/tahiti/CLFS_Revision'));p.add_argument('--out',type=Path);p.add_argument('--profile',choices=['full','smoke'],default='full');p.add_argument('--raw',action='store_true',help='Rebuild input solely from result JSON and queues (slower)');p.add_argument('--only',nargs='+',type=int,choices=range(1,21));p.add_argument('--dpi',type=int,default=240)
    a=p.parse_args();ROOT=a.root.resolve();OUT=(a.out or ROOT/'FIGURES').resolve();PROFILE=a.profile;TABLES=OUT/'overview_tables';OUT.mkdir(parents=True,exist_ok=True);TABLES.mkdir(exist_ok=True);plt.rcParams['savefig.dpi']=a.dpi
    print('[READ ONLY]',ROOT,'[OUTPUT]',OUT,'[PROFILE]',PROFILE,flush=True)
    STORE=Store(ROOT,a.raw)
    if STORE.coverage.empty:raise SystemExit('No matching experimental records. Check --root and --profile.')
    pd.DataFrame([{'method_id':k,'method_name':v} for k,v in NAMES.items()]).to_csv(TABLES/'method_names.csv',index=False)
    errors=[]
    for i in a.only or range(1,21):
        try:globals()[f'fig{i:02d}']()
        except Exception as e:
            errors.append({'figure':i,'error':str(e),'traceback':traceback.format_exc()});print(f'[ERROR] Figure {i:02d}: {e}',flush=True);traceback.print_exc();plt.close('all')
    (OUT/'overview_manifest.json').write_text(json.dumps({'profile':PROFILE,'root':str(ROOT),'sources':sorted(set(STORE.sources)),'figures':FIGURES,'source_tables':USED,'notes':NOTES,'errors':errors},indent=2,ensure_ascii=False))
    pd.DataFrame(FIGURES).to_csv(OUT/'overview_index.csv',index=False)
    print(f'[FINISHED] {len(FIGURES)} figure pairs, {len(errors)} errors. {OUT}',flush=True)
    if errors:sys.exit(1)
if __name__=='__main__':main()
