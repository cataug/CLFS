"""Deterministic real-arithmetic hierarchical bounds + separate finite-sample confidence bounds.
All interval arithmetic here is float64 with guards, not directed-rounded verified arithmetic.
"""
import time,heapq,math
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from core_v3 import dense,sets,squared_rows
EPS=1e-12

def normalized(x):
    X=dense(x).astype(float,copy=True);lo=X.min(0);span=X.max(0)-lo;valid=span>0;Y=(X-lo)/np.where(valid,span,1);return X,Y,valid

def bounds_from_moments(L,U):
    # For graph lower/upper affinity matrices, degree-centered variance is monotone.
    vL=L[2]-L[1]**2/np.maximum(L[0],EPS);vU=U[2]-U[1]**2/np.maximum(U[0],EPS)
    slack=1e-9*np.maximum(1,U[0]); low=np.maximum(L[3]-slack,0)/np.maximum(vU+slack,EPS);high=np.full_like(low,2.);good=vL>slack;high[good]=np.minimum(2.,(U[3,good]+slack[good])/(vL[good]-slack[good]));bad=(low>high)|~np.isfinite(low)|~np.isfinite(high);low[bad]=0;high[bad]=2;return low,high

def certificate_stats(lower,upper,valid,scores,ref=None):
    ix=np.flatnonzero(valid);l=lower[ix];u=upper[ix];count=len(ix);domain=bool(np.array_equal(valid,np.isfinite(scores)));out=dict(cert_applicable=domain,cert_valid_features=count,cert_mean_width=float(np.mean(u-l)) if count else None,cert_median_width=float(np.median(u-l)) if count else None,cert_finite_fraction=float(np.isfinite(u).mean()) if count else 0.)
    membership=[];exclude=[];discovered=[]
    for f in (.1,.2,.5):
        tag=str(f);k=max(1,int(count*f));member=np.zeros(len(valid),bool);excluded=member.copy();ident=member.copy();candidate=False;found=False;gap=None;igap=None
        if 0<k<count:
            # Number of other possible predecessors / definite predecessors (strict ties handled conservatively).
            possible=np.searchsorted(np.sort(l),u,side='right')-1; definite=np.searchsorted(np.sort(u),l,side='left')
            member[ix[possible<k]]=True;excluded[ix[definite>=k]]=True
            sel=ix[np.argsort(u,kind='stable')[:k]];other=np.setdiff1d(ix,sel);igap=float(lower[other].min()-upper[sel].max());found=igap>0
            if found:ident[sel]=True
            if domain:
                chosen=sets(scores,k);other=np.setdiff1d(ix,chosen);gap=float(lower[other].min()-upper[chosen].max());candidate=gap>0
            if f==.2:membership=member;exclude=excluded;discovered=ident
        out.update({f'cert_top_{tag}':bool(candidate),f'identified_top_{tag}':bool(found),f'cert_gap_{tag}':gap,f'identified_gap_{tag}':igap,f'membership_count_{tag}':int(member.sum()),f'exclusion_count_{tag}':int(excluded.sum()),f'decision_fraction_{tag}':float((member|excluded).sum()/max(1,count))})
        if ref is not None:
            match=bool(np.array_equal(np.isfinite(ref),valid));true=set(sets(ref,k));out[f'cert_violation_{tag}']=bool(candidate and (not match or set(sets(scores,k))!=true));out[f'identified_violation_{tag}']=bool(found and (not match or set(np.flatnonzero(ident))!=true));out[f'membership_violation_{tag}']=bool(match and (not set(np.flatnonzero(member)).issubset(true) or bool(set(np.flatnonzero(excluded))&true)))
    if ref is not None:
        sel=np.isfinite(ref)&valid;out['cert_reference_domain_match']=bool(np.array_equal(np.isfinite(ref),valid));out['cert_coverage']=float(np.mean((ref[sel]>=lower[sel]-1e-8)&(ref[sel]<=upper[sel]+1e-8))) if sel.any() else None;out['cert_all_covered']=bool(sel.any() and np.all((ref[sel]>=lower[sel]-1e-8)&(ref[sel]<=upper[sel]+1e-8)))
    out.update(membership_top20=np.asarray(membership,bool),exclusion_top20=np.asarray(exclude,bool),identified_set_top20=np.asarray(discovered,bool))
    return out

class Node:
    def __init__(self,X,Y,ix):
        self.ix=ix;self.n=len(ix);R=X[ix];Z=Y[ix];self.center=R.mean(0);self.radius=math.sqrt(float(np.max(np.sum((R-self.center)**2,axis=1))));self.lo=R.min(0);self.hi=R.max(0);self.s=Z.sum(0);self.q=(Z*Z).sum(0);self.children=None
    def split(self,X,Y,leaf):
        if self.n<=leaf:return None
        if self.children is None:
            j=int(np.argmax(self.hi-self.lo));ix=self.ix[np.argsort(X[self.ix,j],kind='stable')];a=len(ix)//2;self.children=(Node(X,Y,ix[:a]),Node(X,Y,ix[a:]))
        return self.children

def block_base(a,b):
    # All quantities are sums of ordered-edge degree moments and half ordered-edge energy.
    if a is b:
        T=a.n*(a.n-1);M=(a.n-1)*a.s;Q=(a.n-1)*a.q;E=a.n*a.q-a.s*a.s
    else:
        T=2*a.n*b.n;M=b.n*a.s+a.n*b.s;Q=b.n*a.q+a.n*b.q;E=Q-2*a.s*b.s
    return np.vstack([np.full_like(M,T,dtype=float),M,Q,np.maximum(E,0)])

def affinity_interval(a,b,s2,parent=(0.,1.)):
    r=float(np.linalg.norm(a.center-b.center));pad=a.radius+b.radius;gap=np.maximum(0,np.maximum(a.lo-b.hi,b.lo-a.hi));span=np.maximum(abs(a.lo-b.hi),abs(a.hi-b.lo));dlo=max(max(0,r-pad),float(np.linalg.norm(gap)));dhi=min(r+pad,float(np.linalg.norm(span)));slack=1e-8*(1+r+pad+float(np.linalg.norm(span)));l=max(parent[0],max(0.,math.exp(-((dhi+slack)**2)/s2)-1e-13));u=min(parent[1],min(1.,math.exp(-(max(0,dlo-slack)**2)/s2)+1e-13));return (l,u) if l<=u else parent

def exact_block(X,Y,a,b,s2):
    W=np.exp(-cdist(X[a.ix],X[b.ix],'sqeuclidean')/s2);Z=Y[a.ix];V=Y[b.ix];
    if a is b:np.fill_diagonal(W,0.)
    rs=W.sum(1);cs=W.sum(0); T=float(rs.sum());M=rs@Z;Q=rs@(Z*Z);E=.5*(Q+cs@(V*V)-2*np.sum(Z*(W@V),axis=0))
    if a is not b:T*=2;M+=cs@V;Q+=cs@(V*V);E*=2
    return np.vstack([np.full(Y.shape[1],T),M,Q,np.maximum(E,0)])

def priority(base,l,u,boundary,variance,policy):
    if policy=='geometric':return float((u-l)*base[0,0])
    if len(boundary)==0:return float((u-l)*base[0,0])
    return float((u-l)*np.mean((base[3,boundary]+.25*base[2,boundary])/variance[boundary]))

def hierarchical(x,scores,s2,c):
    """Partition all unordered off-diagonal pairs into disjoint tree blocks; exact diagonal.
    First split by uncertainty, then evaluate highest-priority terminal blocks within cumulative caps.
    Exact reference never enters this function. Returns histories and per-checkpoint interval arrays.
    """
    start=time.perf_counter();X,Y,valid=normalized(x);n,d=X.shape;N=n*(n-1);root=Node(X,Y,np.arange(n));leaf=int(c.get('cert_leaf',12));maxblocks=min(int(c.get('cert_blocks',4096)),max(128,8_000_000//max(1,d)));policy=c.get('cert_policy','boundary');rows=[];arrays=[];f=sets(scores,int(np.isfinite(scores).sum()));k=max(1,len(f)//5);boundary=f[max(0,k-8):k+8];var=np.maximum(Y.var(0)*n,1e-10)
    diagonal=np.vstack([np.full(d,n,dtype=float),Y.sum(0),(Y*Y).sum(0),np.zeros(d)]);L=diagonal.copy();U=diagonal.copy();heap=[];terminal=[];serial=0;blocks=0;split_count=0
    def add(a,b,parent=(0.,1.)):
        nonlocal serial,blocks
        B=block_base(a,b)
        if B[0,0]==0:return
        l,u=affinity_interval(a,b,s2,parent);L[:]+=l*B;U[:]+=u*B;serial+=1;blocks+=1;heapq.heappush(heap,(-priority(B,l,u,boundary,var,policy),serial,a,b,l,u))
    add(root,root)
    while heap and blocks<maxblocks-2:
        entry=heapq.heappop(heap);_,_,a,b,l,u=entry
        if a is b:
            children=a.split(X,Y,leaf)
            if children is None:terminal.append(entry);continue
            v,w=children;parts=[(v,v),(v,w),(w,w)]
        else:
            # Split the wider cell if possible; otherwise split its partner.
            if a.radius>=b.radius:
                aa,bb=a,b
            else:aa,bb=b,a
            children=aa.split(X,Y,leaf)
            if children is None:aa,bb=bb,aa;children=aa.split(X,Y,leaf)
            if children is None:terminal.append(entry);continue
            parts=[(v,bb) for v in children]
        base=block_base(a,b);L-=l*base;U-=u*base;blocks-=1;split_count+=1
        for i,j in parts:add(i,j,(l,u))
    terminal.extend(heap);terminal.sort(key=lambda t:(t[0],t[1]));used=0;exact_calls=0;remaining=terminal;fractions=c.get('cert_grid',[0.,.02,.1,.2]);cap=int(c.get('cert_pair_cap',2_000_000));cap=min(cap,max(1,150_000_000//max(1,d)))
    for fraction in fractions:
        budget=min(int(float(fraction)*N),cap);next_=[]
        for entry in remaining:
            _,_,a,b,l,u=entry;cost=a.n*(a.n-1) if a is b else 2*a.n*b.n
            if used+cost>budget or a.n*b.n>500_000:next_.append(entry);continue
            B=block_base(a,b);E=exact_block(X,Y,a,b,s2);L+=E-l*B;U+=E-u*B;used+=cost;exact_calls+=1
        remaining=next_;lo,hi=bounds_from_moments(L,U);lo[~valid]=np.nan;hi[~valid]=np.nan;rows.append(dict(cert_kind='hierarchical',cert_policy=policy,cert_fraction=float(fraction),cert_pair_budget=budget,cert_pairs_evaluated=used,cert_exact_fraction=used/max(1,N),cert_blocks=blocks,cert_splits=split_count,cert_exact_blocks=exact_calls,cert_runtime=time.perf_counter()-start,cert_numeric_only=True));arrays.append((lo.copy(),hi.copy()))
    return rows,arrays,valid

def probabilistic(x,scores,s2,c):
    """Independent uniform off-diagonal ordered pairs with replacement; simultaneous empirical
    Bernstein bounds over features, moments, both sides and predetermined checkpoints.
    Uses exact diagonal; no data-dependent sampling or reference. Confidence, not deterministic proof.
    """
    start=time.perf_counter();X,Y,valid=normalized(x);n,d=X.shape;N=n*(n-1);rng=np.random.default_rng(c['seed']+739101);grid=c.get('prob_grid',[.002,.01,.05,.2]);counts=[max(2,min(int(N*f),int(c.get('prob_pair_cap',200000)))) for f in grid];alpha=float(c.get('confidence_alpha',.05));log=math.log(4*(4*d)*len(counts)/alpha);s=np.zeros((4,d));ss=s.copy();used=0;rows=[];arrays=[];block=max(1,min(2048,500_000//max(1,d)));seen=set();diag=np.vstack([np.full(d,n,dtype=float),Y.sum(0),(Y*Y).sum(0),np.zeros(d)])
    for fraction,cap in zip(grid,counts):
        while used<cap:
            b=min(block,cap-used);i=rng.integers(n,size=b);j=rng.integers(n-1,size=b);j+=j>=i;w=np.exp(-squared_rows(X[i]-X[j])/s2);A=Y[i];B=Y[j];v=(np.broadcast_to(w[:,None],A.shape),w[:,None]*(A+B)*.5,w[:,None]*(A*A+B*B)*.5,w[:,None]*(A-B)**2*.5)
            for k,Z in enumerate(v):s[k]+=Z.sum(0);ss[k]+=(Z*Z).sum(0)
            seen.update((i.astype(np.int64)*n+j).tolist());used+=b
        mu=s/used;var=np.maximum((ss-s*s/used)/(used-1),0.);ran=np.array([1.,1.,1.,.5])[:,None];rad=np.sqrt(2*var*log/used)+7*ran*log/(3*(used-1));L=diag+N*np.maximum(mu-rad,0.);U=diag+N*np.minimum(mu+rad,ran);slack=1e-9*np.maximum(1,U[0]);vL=np.maximum(0,L[2]-U[1]**2/np.maximum(L[0],EPS));vU=np.maximum(0,U[2]-L[1]**2/np.maximum(U[0],EPS));lo=np.maximum(0,L[3]-slack)/np.maximum(vU+slack,EPS);hi=np.full(d,2.);good=vL>slack;hi[good]=np.minimum(2.,(U[3,good]+slack[good])/(vL[good]-slack[good]));bad=(lo>hi)|~np.isfinite(lo)|~np.isfinite(hi);lo[bad]=0;hi[bad]=2;lo[~valid]=np.nan;hi[~valid]=np.nan;rows.append(dict(cert_kind='probabilistic',cert_policy='uniform_iid',cert_fraction=float(fraction),cert_pair_budget=cap,cert_pairs_evaluated=used,cert_exact_fraction=used/max(1,N),cert_unique_ordered_pairs=len(seen),cert_unique_fraction=len(seen)/max(1,N),cert_runtime=time.perf_counter()-start,confidence_level=1-alpha,cert_numeric_only=True));arrays.append((lo.copy(),hi.copy()))
    return rows,arrays,valid

def probabilistic_cv(x,scores,s2,c,Z,P):
    """Independent residual sampling around a known positive low-rank control variate.
    Exact surrogate moments plus exact diagonal correction; confidence bounds on residual only.
    Conditional on the fixed candidate graph. RBF true weights and rescaled surrogate in [0,1].
    """
    start=time.perf_counter();X,Y,valid=normalized(x);n,d=X.shape;N=n*(n-1);H=np.asarray(Z@P);hn=np.einsum('ij,ij->i',H,H);H/=math.sqrt(max(1.,float(hn.max()))*(1+1e-12));hn=np.einsum('ij,ij->i',H,H);mass=H.sum(0);deg=H@mass;T=float(deg.sum());center=deg@Y/max(T,EPS);Y-=center;G=H.T@Y;M=deg@Y;Q=deg@(Y*Y);E=Q-(G*G).sum(0);dw=1-hn;base=np.vstack([np.full(d,T+dw.sum()),M+dw@Y,Q+dw@(Y*Y),E]);rng=np.random.default_rng(c['seed']+739103);grid=c.get('prob_grid',[.002,.01,.05,.2]);counts=[max(2,min(int(N*f),int(c.get('prob_pair_cap',200000)))) for f in grid];alpha=float(c.get('confidence_alpha',.05));log=math.log(4*(4*d)*len(counts)/alpha);s=np.zeros((4,d));ss=s.copy();rows=[];arrays=[];seen=set();used=0;block=max(1,min(2048,500_000//max(1,d)));R=np.array([1.,1.,1.,.5])[:,None]
    for fraction,cap in zip(grid,counts):
        while used<cap:
            b=min(block,cap-used);i=rng.integers(n,size=b);j=rng.integers(n-1,size=b);j+=j>=i;w=np.exp(-squared_rows(X[i]-X[j])/s2)-np.einsum('ij,ij->i',H[i],H[j]);A=Y[i];B=Y[j];v=(np.broadcast_to(w[:,None],A.shape),w[:,None]*(A+B)*.5,w[:,None]*(A*A+B*B)*.5,w[:,None]*(A-B)**2*.5)
            for k,V in enumerate(v):s[k]+=V.sum(0);ss[k]+=(V*V).sum(0)
            seen.update((i.astype(np.int64)*n+j).tolist());used+=b
        mu=s/used;var=np.maximum((ss-s*s/used)/(used-1),0.);rad=np.sqrt(2*var*log/used)+7*(2*R)*log/(3*(used-1));L=base+N*np.maximum(mu-rad,-R);U=base+N*np.minimum(mu+rad,R);L[0]=np.maximum(L[0],n);L[2:]=np.maximum(L[2:],0.);U[0]=np.minimum(U[0],n*n);mx=np.maximum(abs(L[1]),abs(U[1]));mn=np.where((L[1]<=0)&(U[1]>=0),0,np.minimum(abs(L[1]),abs(U[1])));slack=1e-9*np.maximum(1,U[0]);vL=np.maximum(0,L[2]-mx*mx/np.maximum(L[0],EPS));vU=np.maximum(0,U[2]-mn*mn/np.maximum(U[0],EPS));lo=np.maximum(0,L[3]-slack)/np.maximum(vU+slack,EPS);hi=np.full(d,2.);good=vL>slack;hi[good]=np.minimum(2.,(U[3,good]+slack[good])/(vL[good]-slack[good]));bad=(lo>hi)|~np.isfinite(lo)|~np.isfinite(hi)|np.any(L>U,axis=0);lo[bad]=0;hi[bad]=2;lo[~valid]=np.nan;hi[~valid]=np.nan;rows.append(dict(cert_kind='probabilistic_cv',cert_policy='low_rank_residual_iid',cert_fraction=float(fraction),cert_pair_budget=cap,cert_pairs_evaluated=used,cert_exact_fraction=used/max(1,N),cert_unique_ordered_pairs=len(seen),cert_unique_fraction=len(seen)/max(1,N),cert_runtime=time.perf_counter()-start,confidence_level=1-alpha,cv_residual_weight_std=float(np.sqrt(var[0,0])),cert_numeric_only=True));arrays.append((lo.copy(),hi.copy()))
    return rows,arrays,valid
