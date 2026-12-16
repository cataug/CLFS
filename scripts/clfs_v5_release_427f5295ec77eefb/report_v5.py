"""Final V5 tables, matched statistics and compact figures. Avoid log-axis failure for CPU-only VRAM."""
from pathlib import Path
import sys,platform,os,hashlib,traceback,math
import numpy as np
import pandas as pd
import psutil
from scipy.stats import friedmanchisquare

def make_report(profile,frames,OUT,REPORT,VERSION,paired,summary,atomic,log):
    R,D,H,C=frames;folder=OUT/'STATS'/profile;fig=OUT/'FIGURES'/profile;folder.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    for name,f in [('runs',R),('downstream',D),('factor_history',H),('certificate_history',C)]:f.to_csv(folder/f'{name}.csv',index=False)
    if R.empty:log('No jobs registered');return
    r=R[R.status=='done'].copy();pd.crosstab(R.stage,R.status,margins=True).to_csv(folder/'status.csv');pd.crosstab(R.method,R.status,margins=True).to_csv(folder/'reliability.csv');R[R.status.isin(['failed','skipped'])].to_csv(folder/'failures_skips.csv',index=False)
    if r.empty:log('No successful jobs');return
    main=r[r.stage=='V51'];b=r[r.stage=='V52'].copy();scale=r[r.stage=='V56'].copy();rob=r[r.stage=='V55'].copy()
    quality=['spearman','kendall','jaccard_frac_0.2','score_mae','relative_l2','runtime_method','stored_graph_bytes','peak_rss_bytes','peak_vram_bytes','common_features','valid_reference','invalid_score_range','negative_scores','min_degree','raw_nonpositive_degrees','diag_repaired_rows','cone_repaired_rows','spectral_interpolation_relative_error']
    for fr in (r,b,scale):
        for col in ['stored_graph_bytes','peak_rss_bytes','peak_vram_bytes','candidate_buffer_bytes']:
            if col in fr:fr[col.replace('_bytes','_MiB')]=fr[col]/1048576
    if not b.empty:b['actual_bytes_per_row']=b.stored_graph_bytes/b.n_actual
    T={}
    T['main_summary']=summary(main,['method'],quality,dataset_weight=True)
    T['budget_summary']=summary(b,['budget_per_row','method'],quality+['within_budget','actual_bytes_per_row','effective_m','effective_q','effective_k0','adaptive_candidates','adaptive_q','adaptive_k'],dataset_weight=True)
    T['factor_gain']=summary(main[main.method.isin(['v4_score','v5_rank'])],['method'],['initial_spearman','delta_spearman','initial_jaccard','delta_jaccard','score_accepted','mse_train_initial','mse_train_final','mse_audit_initial','mse_audit_final','rank_audit_initial','rank_audit_final','rank_pairs_train'],dataset_weight=True)
    T['scaling_summary']=summary(scale,['dataset','n_actual','device','method'],['runtime_method','stored_graph_MiB','peak_rss_MiB','peak_vram_MiB','peak_rss_increment_bytes','raw_nonpositive_degrees','invalid_score_range'])
    T['robustness_summary']=summary(rob,['dataset','d','imbalance','method'],quality,dataset_weight=True)
    if not C.empty:
        if 'cert_large' not in C:C['cert_large']=False
        C['cert_large']=C.cert_large.map(lambda x:bool(x) if pd.notna(x) else False)
        cols=['cert_pairs_evaluated','cert_exact_fraction','cert_unique_fraction','cert_all_covered','gap_pair_coverage','cert_mean_width','cert_applicable','independent_cert_top20','gap_cert_top20','independent_identified_top20','gap_identified_top20','independent_decision_fraction','gap_decision_fraction','gap_new_forward_edges','gap_new_reverse_edges','gap_tested_edges','gap_membership_count','gap_exclusion_count','gap_violation','independent_violation','gap_membership_violation','independent_membership_violation','cert_runtime']
        keys=['method','n','cert_large','cert_fraction'];T['certificate_summary']=summary(C,keys,cols)
        cc=['independent_cert_top20','gap_cert_top20','independent_identified_top20','gap_identified_top20','gap_violation','independent_violation','gap_membership_violation','independent_membership_violation'];cc=[z for z in cc if z in C]
        a=C.copy()
        for z in cc:a[z]=pd.to_numeric(a[z],errors='coerce')
        g=a.groupby(keys,dropna=False);z=g[cc].sum(min_count=1);z['runs']=g.size();T['certificate_counts']=z.reset_index()
    if not D.empty:T['downstream_summary']=summary(D,['stage','classifier','fraction','method'],['macro_f1','balanced_accuracy','minority_recall','nmi','ari','micro_f1','hamming_loss','cluster_accuracy'],dataset_weight=True)
    for name,t in T.items():t.to_csv(folder/f'{name}.csv',index=False)
    # Dataset-level paired tests. Holm within each focal-method/metric/config family (as in V4).
    def tests(z,metrics,unit,bases,tag):
        v=[]
        for base in bases:
            if base not in z.method.unique():continue
            for metric in metrics:
                for q in paired(z,metric,unit,base=base):
                    if metric in ('score_mae','runtime_method','hamming_loss'):
                        q['better_datasets']=q['losses'];q['worse_datasets']=q['wins']
                    else:q['better_datasets']=q['wins'];q['worse_datasets']=q['losses']
                    v.append(q|tag)
        return v
    mets=['spearman','jaccard_frac_0.2','score_mae'];pairs=tests(main,mets,['dataset','seed'],['v5_rank','v5_hybrid'],{}) if not main.empty else []
    pd.DataFrame(pairs).to_csv(folder/'paired_main.csv',index=False)
    bt=[]
    if not b.empty:
        for B,z in b.groupby('budget_per_row'):
            bt+=tests(z,mets+['runtime_method'],['dataset','seed'],['v5_rank','v5_hybrid','v5_adaptive'],{'budget_per_row':B})
    pd.DataFrame(bt).to_csv(folder/'paired_budget.csv',index=False)
    dt=[]
    if not D.empty:
        for (stage,clf,frac),z in D.groupby(['stage','classifier','fraction']):
            dt+=tests(z,['macro_f1','balanced_accuracy','minority_recall','nmi','ari'],['dataset','seed'],['v5_rank','v5_hybrid'],dict(stage=stage,classifier=clf,fraction=frac))
    pd.DataFrame(dt).to_csv(folder/'paired_downstream.csv',index=False)
    # Friedman restricted to complete matched cases: no imputation of failed baselines.
    fr=[]
    for metric in mets[:2]:
        if metric not in main:continue
        z=main.pivot_table(index=['dataset','seed'],columns='method',values=metric).dropna().groupby(level=0).mean()
        if len(z)>=3 and z.shape[1]>=3:
            ans=friedmanchisquare(*[z[q] for q in z]);fr.append(dict(metric=metric,datasets=len(z),methods=z.shape[1],statistic=ans.statistic,p=ans.pvalue))
    pd.DataFrame(fr).to_csv(folder/'friedman.csv',index=False)
    # All panels with guards for no positive values; each figure isolated.
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.facecolor':'#FAF8F2','axes.facecolor':'#FCF8F1','font.size':12,'axes.labelsize':13,'axes.titlesize':15,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42});cmap=plt.get_cmap('viridis');errors=[]
    def save(f,name):
        try:f.tight_layout();f.savefig(fig/f'{name}.pdf',bbox_inches='tight');f.savefig(fig/f'{name}.png',dpi=180,bbox_inches='tight')
        except Exception as e:errors.append((name,str(e)));log(f'FIGURE ERROR {name}: {e}')
        finally:plt.close(f)
    def bar(tab,field,name):
        if tab.empty or field not in tab:return
        z=tab[['method',field]].dropna().sort_values(field)
        if z.empty:return
        f,a=plt.subplots(figsize=(8,4.6));a.barh(z.method,z[field],color=cmap(np.linspace(.18,.85,len(z))));a.set_xlabel(field);a.grid(axis='x',alpha=.15);save(f,name)
    for metric in mets:bar(T['main_summary'],metric,'01_main_'+metric)
    g=T['budget_summary']
    if not g.empty:
        for metric in mets+['actual_bytes_per_row','runtime_method']:
            if metric not in g:continue
            f,a=plt.subplots(figsize=(8,4.6))
            for i,(m,z) in enumerate(g.groupby('method')):
                z=z.sort_values('budget_per_row');a.plot(z.budget_per_row,z[metric],'o-',label=m,color=cmap(.10+.8*i/max(1,g.method.nunique()-1)))
            a.set(xscale='log',xlabel='Graph storage budget (bytes/sample)',ylabel=metric);a.legend(fontsize=8);save(f,'02_budget_'+metric)
    if 'certificate_summary' in T:
        g=T['certificate_summary'];g=g[~g.cert_large]
        for metric in ['cert_top20','decision_fraction','identified_top20']:
            f,a=plt.subplots(figsize=(8,4.6))
            for i,(m,z) in enumerate(g.groupby('method')):
                z=z.sort_values('cert_fraction')
                for kind,ls in [('independent','--'),('gap','-')]:
                    col=kind+'_'+metric
                    if col in z:a.plot(z.cert_exact_fraction,z[col],ls,marker='o',label=f'{m}: {kind}',color=cmap(.2+.55*i/max(1,g.method.nunique()-1)))
            a.set(xlabel='Pair draws / ordered pairs',ylabel=metric);a.legend(fontsize=8);save(f,'03_cert_'+metric)
    if not scale.empty:
        for field in ['runtime_method','stored_graph_MiB','peak_rss_MiB','peak_vram_MiB']:
            if field not in scale:continue
            z=scale.groupby(['dataset','method'],dropna=False)[field].mean().unstack()
            if z.dropna(how='all').empty:continue
            f,a=plt.subplots(figsize=(10,5));z.plot.bar(ax=a,color=cmap(np.linspace(.12,.85,len(z.columns))),width=.8)
            vals=z.to_numpy(float)
            if np.any(np.isfinite(vals)&(vals>0)):a.set_yscale('log')
            a.set_ylabel(field);a.set_xlabel('Dataset');a.tick_params(axis='x',rotation=20);a.legend(fontsize=8);save(f,'04_scale_'+field)
    if 'downstream_summary' in T:
        z=T['downstream_summary'];z=z[(z.stage=='V54')&(z.fraction==.25)]
        for clf,h in z.groupby('classifier'):bar(h,'nmi' if clf=='kmeans' else 'macro_f1','05_downstream_'+clf)
    atomic(REPORT/f'figure_status_{profile}.json',{'errors':errors})
    import importlib.metadata as md
    mods={}
    for name in ['numpy','scipy','scikit-learn','pandas','joblib','psutil','matplotlib','torch']:
        try:mods[name]=md.version(name)
        except md.PackageNotFoundError:mods[name]=None
    atomic(REPORT/f'environment_{profile}.json',dict(version=VERSION,python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),ram=psutil.virtual_memory().total,packages=mods,script_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},certificate='probabilistic simultaneous empirical Bernstein per run; guarded float64; not deterministic',evaluation='previously exposed dataset partition, new fixed seeds, allocation chosen by independent probes',profiling='full method wall time, fresh scale workers; memory for stored representation separate from RSS/VRAM'))
    log(f'STATS {folder} ({len(r)} completed)');log(f'FIGURES {fig} ({len(errors)} figure errors)')
    print(pd.crosstab(R.stage,R.status,margins=True).to_string())
    for name,cols in [
        ('main_summary',['method','spearman','jaccard_frac_0.2','score_mae','runtime_method','invalid_score_range','runs','datasets']),
        ('factor_gain',['method','initial_spearman','delta_spearman','initial_jaccard','delta_jaccard','score_accepted','mse_audit_initial','mse_audit_final','rank_audit_initial','rank_audit_final','runs']),
        ('budget_summary',['budget_per_row','method','spearman','jaccard_frac_0.2','score_mae','actual_bytes_per_row','within_budget','effective_q','effective_k0','runs','datasets']),
        ('certificate_summary',['method','n','cert_fraction','cert_exact_fraction','independent_cert_top20','gap_cert_top20','independent_decision_fraction','gap_decision_fraction','gap_pair_coverage','gap_new_forward_edges','gap_new_reverse_edges','gap_violation','runs']),
        ('scaling_summary',['dataset','n_actual','device','method','runtime_method','stored_graph_MiB','peak_rss_MiB','peak_vram_MiB','runs']),
        ('downstream_summary',['stage','classifier','fraction','method','macro_f1','balanced_accuracy','minority_recall','nmi','runs'])]:
        if name not in T or T[name].empty:continue
        z=T[name]
        if name=='downstream_summary':z=z[z.fraction.isin([.25,1.])]
        print('\n===',name,'===\n',z[[c for c in cols if c in z]].to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    if pairs:
        pp=pd.DataFrame(pairs);cols=['base','other','metric','datasets','matched_pairs','mean_delta','ci95_low','ci95_high','p_holm']
        print('\n=== paired_main ===\n',pp[cols].to_string(index=False,float_format=lambda x:f'{x:.5g}'))

    if bt:
        pp=pd.DataFrame(bt);keep=((pp.base=='v5_rank')&(pp.other=='v4_score'))|((pp.base=='v5_hybrid')&(pp.other.isin(['nystrom','nys_cone','nys_diag'])))|((pp.base=='v5_adaptive')&(pp.other=='v5_hybrid'));cols=['budget_per_row','base','other','metric','datasets','mean_delta','ci95_low','ci95_high','p_holm']
        print('\n=== paired_budget (targeted comparisons) ===\n',pp.loc[keep,cols].to_string(index=False,float_format=lambda x:f'{x:.5g}'))
