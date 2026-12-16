"""Simultaneous empirical-Bernstein comparison intervals with common low-rank control variate.
The certificate is probabilistic, conditional on the fixed candidate; floating-point guarded,
not directed-rounding validated numerics. Candidate pairs/checkpoints selected before draws.
"""
import math,time,heapq
import numpy as np
from core_v3 import squared_rows,sets
from cert_v4 import normalized
EPS=1e-15

def mul(a,b,c,d):
    v=np.stack([a*c,a*d,b*c,b*d]);return v.min(0),v.max(0)

def square(a,b):
    return np.where((a<=0)&(b>=0),0.,np.minimum(a*a,b*b)),np.maximum(a*a,b*b)

def quotient(a,b,c,d):
    return mul(a,b,1/np.maximum(d,EPS),1/np.maximum(c,EPS))

def moments_bounds(L,U,diag_var):
    tl=np.maximum(L[0],EPS);tu=np.maximum(U[0],tl);ml,mh=square(L[1],U[1]);sl,sh=quotient(ml,mh,tl,tu)
    vl=np.maximum(diag_var,L[2]-sh);vu=np.maximum(vl,U[2]-sl)
    el=np.maximum(0,L[3]);eu=np.maximum(el,U[3]);lo=np.clip(el/np.maximum(vu,EPS),0.,2.);hi=np.clip(eu/np.maximum(vl,EPS),0.,2.)
    bad=(lo>hi)|~np.isfinite(lo)|~np.isfinite(hi)|np.any(L>U,axis=0)|(vl<=EPS)
    lo[bad]=0.;hi[bad]=2.
    return lo,hi,vl,vu

def gap_bounds(L,U,pL,pU,a,b,t,lo,hi,vl,vu):
    """Bound S_b - S_a directly.
    For normalized features, V_f=Q_f-M_f^2/T.
    D=E_b-E_a-t*(Q_b-Q_a), C=(M_b^2-M_a^2)/T.
    S_b-S_a=[D+t*C+(t-S_a)*(Q_b-Q_a-C)]/V_b.
    Paired D, delta Q, delta M and sum M intervals share the same draws.
    """
    if not len(a):return np.empty(0),np.empty(0)
    cl,ch=mul(pL[2],pU[2],pL[3],pU[3]);cl,ch=quotient(cl,ch,L[0,a],U[0,a])
    dl,dh=pL[1]-ch,pU[1]-cl
    wl,wh=mul(t-hi[a],t-lo[a],dl,dh)
    numl=pL[0]+t*cl+wl;numh=pU[0]+t*ch+wh
    gl,gh=quotient(numl,numh,vl[b],vu[b])
    # Intersect with independent difference bounds; if a numerical inversion occurs abstain.
    gl=np.maximum(gl,lo[b]-hi[a]);gh=np.minimum(gh,hi[b]-lo[a])
    bad=(gl>gh)|~np.isfinite(gl)|~np.isfinite(gh)|(vl[b]<=EPS)|(L[0,a]<=EPS)|np.any(pL>pU,axis=0)|np.any(L[:,a]>U[:,a],axis=0)|np.any(L[:,b]>U[:,b],axis=0);gl[bad]=lo[b[bad]]-hi[a[bad]];gh[bad]=hi[b[bad]]-lo[a[bad]]
    return gl,gh

def chosen_pairs(scores,valid,cap):
    ix=np.flatnonzero(valid & np.isfinite(scores));ordered=ix[np.argsort(scores[ix],kind='stable')];k=max(1,int(len(ordered)*.2));sel=ordered[:k];out=ordered[k:]
    # Heap enumerates nearest boundary gaps, no quadratic candidate materialization.
    h=[(float(scores[out[0]]-scores[a]),int(a),0) for a in sel] if len(out) else []
    heapq.heapify(h);pairs=[]
    while h and len(pairs)<cap:
        _,a,j=heapq.heappop(h);pairs.append((a,int(out[j])))
        if j+1<len(out):heapq.heappush(h,(float(scores[out[j+1]]-scores[a]),a,j+1))
    arr=np.asarray(pairs,dtype=np.int64).reshape(-1,2);return sel,out,arr[:,0],arr[:,1]

def decisions(lo,hi,valid,scores,a,b,gl,gh):
    """Full-domain counts; untested cross-pairs must be proven via individual intervals."""
    ids=np.flatnonzero(valid);d=len(ids);k=max(1,int(d*.2));domain=np.array_equal(valid,np.isfinite(scores));me=np.zeros(len(valid),bool);ex=me.copy();ind_me=me.copy();ind_ex=me.copy();full=False;ind_full=False;new=0;rev=0
    if 0<k<d:
        before=np.zeros(len(valid),np.int64);after=before.copy()
        before[ids]=np.searchsorted(np.sort(hi[ids]),lo[ids],side='left')
        after[ids]=d-np.searchsorted(np.sort(lo[ids]),hi[ids],side='right')
        ind_me=valid&(after>=d-k);ind_ex=valid&(before>=k)
        pos=(gl>0)&(hi[a]>=lo[b]);neg=(gh<0)&(hi[b]>=lo[a])
        np.add.at(before,b[pos],1);np.add.at(after,a[pos],1);np.add.at(before,a[neg],1);np.add.at(after,b[neg],1)
        new=int(pos.sum());rev=int(neg.sum());me=valid&(after>=d-k);ex=valid&(before>=k)
        if domain:
            sel=sets(scores,k);other=np.setdiff1d(ids,sel);missing=int(np.sum(np.searchsorted(np.sort(lo[other]),hi[sel],side='right')))
            ind_full=missing==0;full=missing==new
    return dict(cert_applicable=bool(domain),cert_valid_features=d,cert_mean_width=float(np.mean(hi[ids]-lo[ids])) if d else None,
        independent_cert_top20=bool(ind_full),gap_cert_top20=bool(full),independent_identified_top20=bool(0<k<d and ind_me.sum()==k),gap_identified_top20=bool(0<k<d and me.sum()==k),
        independent_decision_fraction=float((ind_me|ind_ex).sum()/max(1,d)),gap_decision_fraction=float((me|ex).sum()/max(1,d)),
        gap_membership_count=int(me.sum()),gap_exclusion_count=int(ex.sum()),gap_new_forward_edges=new,gap_new_reverse_edges=rev,gap_tested_edges=len(a),gap_direct_positive=int((gl>0).sum()),gap_direct_negative=int((gh<0).sum())),me,ex,ind_me,ind_ex

def empirical(s,ss,N,ran,log):
    mu=s/N;var=np.maximum((ss-s*s/N)/(N-1),0.);rad=np.sqrt(2*var*log/N)+7*2*ran*log/(3*(N-1))+1e-12*np.maximum(1,ran)
    return np.maximum(mu-rad,-ran),np.minimum(mu+rad,ran)

def gap_certificate(x,scores,s2,c,Z,P,ref=None):
    start=time.perf_counter();X,Y,valid=normalized(x);n,d=X.shape;N=n*(n-1);scale0=N/(n*n)
    H=np.asarray(Z@P);hn=np.einsum('ij,ij->i',H,H);H/=math.sqrt(max(1.,float(hn.max()))*(1+1e-12));hn=np.einsum('ij,ij->i',H,H);degree=H@H.sum(0);T=degree.sum();center=degree@Y/max(T,EPS);Y-=center
    # Positive feature scaling improves comparability of residual differences, leaves Laplacian Score unchanged.
    scale=np.sqrt(np.maximum(degree@(Y*Y)/max(T,EPS),1e-6));Y/=scale
    G=H.T@Y;M=degree@Y;Q=degree@(Y*Y);E=np.maximum(Q-(G*G).sum(0),0);dw=1-hn
    base=np.vstack([np.full(d,T+dw.sum()),M+dw@Y,Q+dw@(Y*Y),E])/(n*n)
    diag_var=np.sum((Y-Y.mean(0))**2,axis=0)/(n*n);diag_var=np.maximum(diag_var*(1-1e-10),0.)
    sel,out,a,b=chosen_pairs(scores,valid,int(c.get('gap_max_pairs',512)));t=np.clip(scores[a],0.,2.);pbase=np.vstack([(base[3,b]-base[3,a])-t*(base[2,b]-base[2,a]),base[2,b]-base[2,a],base[1,b]-base[1,a],base[1,b]+base[1,a]])
    ymax=np.max(abs(Y),axis=0);qmax=ymax*ymax;emax=.5*(Y.max(0)-Y.min(0))**2;R=np.vstack([np.ones(d),ymax,qmax,emax]);RP=np.vstack([np.maximum(emax[a]+t*qmax[b],emax[b]+t*qmax[a]),np.maximum(qmax[a],qmax[b]),ymax[a]+ymax[b],ymax[a]+ymax[b]])
    grid=c.get('prob_grid',[.01,.05,.2]);counts=[max(2,min(int(N*f),int(c.get('prob_pair_cap',120000)))) for f in grid];alpha=float(c.get('confidence_alpha',.05))
    # Union across both sides, all fixed feature/pair quantities, all checkpoints.
    log=math.log(4*max(1,4*d+4*len(a))*len(counts)/alpha);rng=np.random.default_rng(c['seed']+839103);s=np.zeros((4,d));ss=s.copy();ps=np.zeros((4,len(a)));pss=ps.copy();seen=set();used=0;rows=[];arrays={k:[] for k in ('cert_lower','cert_upper','gap_lower','gap_upper','cert_membership','cert_exclusion','independent_membership','independent_exclusion')}
    block=max(1,min(1024,500_000//max(1,d+len(a)),1_000_000//max(1,X.shape[1])))
    def accum(dst,dst2,val,k):
        dst[k]+=val.sum(0);dst2[k]+=(val*val).sum(0)
    for fraction,cap in zip(grid,counts):
        while used<cap:
            z=min(block,cap-used);i=rng.integers(n,size=z);j=rng.integers(n-1,size=z);j+=j>=i
            w=np.exp(-squared_rows(X[i]-X[j])/s2)-np.einsum('ij,ij->i',H[i],H[j]);A=Y[i];B=Y[j]
            m=(A+B)*.5;q=(A*A+B*B)*.5;e=(A-B)**2*.5;w=w[:,None]
            for k,val in enumerate((np.broadcast_to(w,A.shape),w*m,w*q,w*e)):accum(s,ss,val,k)
            if len(a):
                dq=q[:,b]-q[:,a];de=e[:,b]-e[:,a];dm=m[:,b]-m[:,a];sm=m[:,b]+m[:,a]
                for k,val in enumerate((w*(de-t*dq),w*dq,w*dm,w*sm)):accum(ps,pss,val,k)
            seen.update((i.astype(np.int64)*n+j).tolist());used+=z
        l,u=empirical(s,ss,used,R,log);L=base+scale0*l;U=base+scale0*u
        # Additional conservative guards on floating-point accumulation.
        pad=1e-11*np.maximum(1.,np.abs(base)+R);L-=pad;U+=pad;L[0]=np.maximum(L[0],1/n);U[0]=np.minimum(U[0],1.)
        ll,uu=empirical(ps,pss,used,RP,log);pl=pbase+scale0*ll;pu=pbase+scale0*uu;pad=1e-11*np.maximum(1.,abs(pbase)+RP);pl-=pad;pu+=pad
        lo,hi,vl,vu=moments_bounds(L,U,diag_var);lo[~valid]=np.nan;hi[~valid]=np.nan;gl,gh=gap_bounds(L,U,pl,pu,a,b,t,lo,hi,vl,vu)
        st,me,ex,im,ie=decisions(lo,hi,valid,scores,a,b,gl,gh)
        row=dict(cert_kind='gap_cv',cert_policy='paired_residual_intervals',cert_fraction=float(fraction),cert_pair_budget=cap,cert_pairs_evaluated=used,cert_exact_fraction=used/max(1,N),cert_unique_fraction=len(seen)/max(1,N),confidence_level=1-alpha,cert_numeric_only=True,cert_runtime=time.perf_counter()-start,**st)
        if ref is not None:
            ok=valid&np.isfinite(ref);domain=np.array_equal(valid,np.isfinite(ref));k=max(1,int(valid.sum()*.2));truth=set(sets(ref,k));chosen=set(sets(scores,k))
            row.update(reference_domain_match=bool(domain),cert_all_covered=bool(ok.any() and np.all((ref[ok]>=lo[ok]-1e-8)&(ref[ok]<=hi[ok]+1e-8))),
                gap_pair_coverage=float(np.mean((ref[b]-ref[a]>=gl-1e-8)&(ref[b]-ref[a]<=gh+1e-8))) if len(a) and np.all(np.isfinite(ref[np.r_[a,b]])) else None,
                independent_violation=bool(row['independent_cert_top20'] and (not domain or chosen!=truth)),gap_violation=bool(row['gap_cert_top20'] and (not domain or chosen!=truth)),
                gap_membership_violation=bool(domain and (not set(np.flatnonzero(me)).issubset(truth) or set(np.flatnonzero(ex))&truth)),independent_membership_violation=bool(domain and (not set(np.flatnonzero(im)).issubset(truth) or set(np.flatnonzero(ie))&truth)))
        rows.append(row)
        for key,v in zip(arrays,(lo,hi,gl,gh,me,ex,im,ie)):arrays[key].append(v.copy())
    arrays={k:np.stack(v) for k,v in arrays.items()};arrays['gap_pair_ids']=np.column_stack([a,b])
    return rows,arrays
