"""Candidate-pool sensitivity at frozen scores, exact small pools and seeded reduction."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json, math, time, sys, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from numba import njit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path(os.environ.get('NPJ_DATA1_SCREENING', str(ROOT/"reproducibility/source_data/Supplementary_Data_1/screening")))
CUTS = np.linspace(.05, .5, 40)
F0 = .075625
BASE = set("Hf Mo Nb Ta Ti V W Zr".split())

@njit(cache=True)
def rankfrac(v):
    idx=np.argsort(-v)
    q=np.empty(len(v))
    i=0
    while i<len(v):
        j=i+1
        while j<len(v) and v[idx[j]]==v[idx[i]]:j+=1
        for k in range(i,j):q[idx[k]]=(i+j)/2/len(v)
        i=j
    return q

@njit(cache=True)
def focus_counts(b,e,nfocus=3, convention=0):
    qb=rankfrac(b)
    out=np.zeros(nfocus,np.int64)
    for alpha in CUTS:
        total=0
        greater=np.zeros(nfocus,np.int64);equal=np.zeros(nfocus,np.int64)
        for i in range(len(b)):
            if qb[i]<=alpha:
                total+=1
                for j in range(nfocus):
                    if e[i]>e[j]:greater[j]+=1
                    elif e[i]==e[j]:equal[j]+=1
        if total:
            for j in range(nfocus):
                if qb[j]<=alpha:
                    q=(greater[j]+equal[j]/2)/total
                    if convention==1:q=(greater[j]+(equal[j]+1)/2)/total
                    if convention==2:q=(greater[j]+(equal[j]-1)/2)/max(total-1,1)
                    for eta in CUTS:
                        if q<=eta:out[j]+=1
    return out

@njit(cache=True)
def all_counts(b,e):
    qb=rankfrac(b);out=np.zeros(len(b),np.int64)
    for alpha in CUTS:
        kept=np.where(qb<=alpha)[0]
        if len(kept):
            qe=rankfrac(e[kept])
            for k in range(len(kept)):
                for eta in CUTS:
                    if qe[k]<=eta:out[kept[k]]+=1
    return out

@njit(cache=True)
def cor6(x,y):
    a=rankfrac(-x);b=rankfrac(-y)
    aa=a-a.mean();bb=b-b.mean()
    den=np.sqrt(np.sum(aa*aa)*np.sum(bb*bb))
    if den==0:return np.nan
    return np.sum(aa*bb)/den

@njit(cache=True)
def batch_focus(b,e,pools):
    a=np.empty((len(pools),3),np.int64)
    for i in range(len(pools)):a[i]=focus_counts(b[pools[i]],e[pools[i]])
    return a

def atoms(c):
    import re
    return set(re.findall('[A-Z][a-z]?',c.split(')')[0]))

def summarize(vals):
    a=np.asarray(vals);v=a[np.isfinite(a)]
    result=dict(n=len(a),undefined_fraction=float(1-len(v)/len(a)),mean=float(v.mean()),median=float(np.median(v)))
    for q in [2.5,5,25,75,95,97.5]:result['p'+str(q).replace('.','_')]=float(np.percentile(v,q))
    return result

def index(counts):return (counts/1600-F0)/(1-F0)

def main():
    start=time.perf_counter()
    pool=pd.read_csv(DATA/'frozen_scores_3301.csv',float_precision='round_trip')
    pool['n_metals']=pool.n_metals.astype(int)
    records=pd.read_csv(DATA/'retention_records.csv',float_precision='round_trip')
    focus=records[records.this_work].sort_values(['n_metals','r_min'],ascending=[True,False])
    y=focus.r_min.to_numpy();names=focus['sample'].tolist()
    assert len(focus)==6
    groups={}
    initial=[];restriction=[];budget_rows=[]
    for n in [9,10]:
        g=pool[pool.n_metals==n].set_index('Composition')
        fs=focus[focus.n_metals==n].Composition.tolist()
        g=g.loc[fs+[c for c in g.index if c not in fs]].copy()
        b=g.B_raw.round(8).to_numpy();e=g.EFA_raw.round(8).to_numpy()
        counts=all_counts(b,e)
        np.testing.assert_allclose(index(counts),g.sequential_index,rtol=0,atol=2e-12)
        contain=np.array([len(atoms(c)&BASE) for c in g.index])
        groups[n]=(g,b,e,contain)
        for m in [4,5,6,7,8]:
            ix=np.flatnonzero(contain>=m);c=all_counts(b[ix],e[ix]);q=rankfrac(b[ix]);qe=rankfrac(e[ix])
            assert np.array_equal(ix[:3],np.arange(3))
            restriction.append(dict(order=n,minimum_base_metals=m,size=len(ix),focus_counts=c[:3].tolist()))
            if m==8:
                for k,j in enumerate(ix):
                    initial.append(dict(order=n,composition=g.index[j],sample=names[(0 if n==9 else 3)+k] if k<3 else 'other',B=b[j],EFA=e[j],full_pB=1-rankfrac(b)[j],restricted_pB=1-q[k],full_pE=1-rankfrac(e)[j],restricted_pE=1-qe[k],joint_count=int(c[k]),joint_index=index(c[k])))
                for alpha in CUTS:
                    kept=np.flatnonzero(q<=alpha)
                    ce=rankfrac(e[ix[kept]]) if len(kept) else np.array([])
                    for k,original in enumerate(ix):
                        found=np.flatnonzero(kept==k)
                        budget_rows.append(dict(order=n,composition=g.index[original],alpha=alpha,filter1_survivors=len(kept),filter1_kept=bool(len(found)),conditional_qE=float(ce[found[0]]) if len(found) else np.nan,filter2_grid_inclusions=int(np.sum(ce[found[0]]<=CUTS)) if len(found) else 0))
    pd.DataFrame(initial).to_csv(HERE/'restricted_backbone_scores.csv',index=False)
    pd.DataFrame(budget_rows).to_csv(HERE/'restricted_backbone_grid_trace.csv',index=False)
    res8=np.r_[restriction[4]['focus_counts'],restriction[9]['focus_counts']]
    restricted_rho=cor6(res8,y)
    full_rho=spearmanr(focus.joint_index,focus.r_min).statistic
    print('Restriction',restricted_rho,'full',full_rho,flush=True)
    # Enumerate order-specific pools, then aggregate by the three integer counts.
    distributions={}
    zero=[]
    for n,k in [(9,1),(10,3)]:
        g,b,e,_=groups[n]
        pools=np.array([[0,1,2,*other] for other in combinations(range(3,len(g)),k)],dtype=np.int64)
        vals=batch_focus(b,e,pools)
        u,w=np.unique(vals,axis=0,return_counts=True);distributions[n]=(u,w)
        pd.DataFrame(np.c_[u,w],columns=['focus1_count','focus2_count','focus3_count','pool_frequency']).to_csv(HERE/f'exact_HEC{n}_count_patterns.csv',index=False)
        for j in range(3):zero.append(dict(order=n,sample=names[(0 if n==9 else 3)+j],zero_selection_fraction=float(np.mean(vals[:,j]==0))))
    assert sum(distributions[9][1])*sum(distributions[10][1])==math.comb(217,1)*math.comb(63,3)==8617287
    dist=Counter();undefined=0;ties=0;leader=0;all_unique=[]
    for a,wa in zip(*distributions[9]):
        for b,wb in zip(*distributions[10]):
            cnt=np.r_[a,b];weight=int(wa*wb);r=cor6(cnt,y)
            if np.isfinite(r):dist[round(float(r),12)]+=weight
            else:undefined+=weight
            if len(np.unique(cnt))<6:ties+=weight
            if np.argmax(cnt)==0 and np.sum(cnt==cnt.max())==1:leader+=weight
    exact=pd.DataFrame(sorted(dist.items()),columns=['rho','pool_frequency']);exact['frequency']=exact.pool_frequency/8617287
    exact.to_csv(HERE/'exact_size_matched_rho_distribution.csv',index=False)
    def wquant(q):
        x=exact.pool_frequency.cumsum().to_numpy();target=q*(x[-1]-1)
        def value(k):return exact.rho.iloc[np.searchsorted(x,k,side='right')]
        return float(value(math.floor(target))*(math.ceil(target)-target)+value(math.ceil(target))*(target-math.floor(target))) if target%1 else float(value(int(target)))
    es=dict(exact_pools=8617287,order9_pools=217,order10_pools=39711,unique_order9_patterns=len(distributions[9][0]),unique_order10_patterns=len(distributions[10][0]),restricted_backbone_rho=float(restricted_rho),full_pool_rho=float(full_rho),undefined_fraction=undefined/8617287,any_tied_focus_counts_fraction=ties/8617287,unique_original_leader_fraction=leader/8617287,mean=float(np.average(exact.rho,weights=exact.pool_frequency)),median=wquant(.5),fraction_no_greater_than_backbone=float(exact.loc[exact.rho<=restricted_rho+1e-12,'pool_frequency'].sum()/8617287))
    for q in [.025,.05,.25,.75,.95,.975]:es['quantile_'+str(q)]=wquant(q)
    (HERE/'exact_summary.json').write_text(json.dumps(es,indent=2));pd.DataFrame(zero).to_csv(HERE/'exact_zero_counts.csv',index=False)
    print(es,flush=True)
    rng=np.random.default_rng(20261221)
    fractions=[1,.9,.8,.7,.6,.5,.4,.3,.2,.15,.1,.05]
    conditions=[]
    for frac in fractions:conditions.append((f'fraction_{frac:g}',max(3,round(220*frac)),max(3,round(66*frac)),'fraction'))
    conditions.extend([('absolute_4_6',4,6,'absolute'),('absolute_6_8',6,8,'absolute'),('absolute_10_10',10,10,'absolute')])
    for m in [4,5,6,7,8]:conditions.append((f'matched_base{m}',restriction[m-4]['size'],restriction[5+m-4]['size'],'chemically_matched'))
    cache={};summary=[];raw=[];trajectory=[]
    for label,n9,n10,kind in conditions:
        size=(n9,n10)
        if size not in cache:
            counts=[]
            for n,ns in [(9,n9),(10,n10)]:
                g,b,e,_=groups[n]
                if ns==len(g):v=np.tile(all_counts(b,e)[:3],(10000,1))
                else:
                    # Random keys give sampling without replacement with exchangeable labels.
                    keys=rng.random((10000,len(g)-3));idx=np.argpartition(keys,ns-4,axis=1)[:,:ns-3]+3 if ns>3 else np.empty((10000,0),int)
                    arr=np.c_[np.tile(np.arange(3),(10000,1)),idx]
                    v=batch_focus(b,e,arr)
                counts.append(v)
            allc=np.c_[counts[0],counts[1]];rhos=np.array([cor6(v,y) for v in allc])
            cache[size]=(allc,rhos)
        allc,rhos=cache[size]
        item=dict(condition=label,kind=kind,n9=n9,n10=n10,**summarize(rhos),any_tie_fraction=float(np.mean(np.apply_along_axis(lambda x:len(np.unique(x)),1,allc)<6)),unique_original_leader_fraction=float(np.mean((allc[:,0]==allc.max(1))&(np.sum(allc==allc.max(1)[:,None],axis=1)==1))),mean_unique_counts=float(np.mean([len(np.unique(v)) for v in allc])))
        if kind=='chemically_matched':
            m=int(label[-1]);chem=np.r_[restriction[m-4]['focus_counts'],restriction[5+m-4]['focus_counts']]
            item['chemical_rho']=cor6(chem,y);item['fraction_no_greater_than_chemical']=float(np.mean(rhos<=item['chemical_rho']+1e-12))
        summary.append(item)
        for j,name in enumerate(names):
            vr=np.array([rankdata(-v,method='average')[j] for v in allc])
            trajectory.append(dict(condition=label,sample=name,n9=n9,n10=n10,median_rank=np.median(vr),rank_sd=vr.std(),median_count=np.median(allc[:,j]),zero_selection_fraction=np.mean(allc[:,j]==0),rank_p05=np.percentile(vr,5),rank_p95=np.percentile(vr,95)))
        pd.DataFrame(np.c_[allc,rhos],columns=[*names,'retention_rho']).to_csv(HERE/f'random_{n9}_{n10}.csv.gz',index=False)
        print(label,n9,n10,item['median'],flush=True)
    pd.DataFrame(summary).to_csv(HERE/'random_reduction_summary.csv',index=False);pd.DataFrame(trajectory).to_csv(HERE/'focus_trajectories.csv',index=False)
    # Chemical-specific scores and declared alternatives.
    alternatives=[]
    for m in [4,5,6,7,8]:
        values={key:[] for key in ['original','rank_over_N','rank_minus1_over_Nminus1','global_ranks','arithmetic_fusion','fractional_boundary']}
        for n in [9,10]:
            g,b,e,cont=groups[n];ix=np.flatnonzero(cont>=m)
            for key,c in [('original',0),('rank_over_N',1),('rank_minus1_over_Nminus1',2)]:values[key].extend(focus_counts(b[ix],e[ix],convention=c))
            values['global_ranks'].extend(g.sequential_index.iloc[:3]);values['arithmetic_fusion'].extend((2-rankfrac(b[ix])-rankfrac(e[ix]))[:3]/2)
            # Expected fractional top-fraction budget at each stage with midrank tie groups.
            qb=rankfrac(b[ix]);cf=np.zeros(3)
            for alpha in CUTS:
                higher=np.sum(b[ix,None]<b[ix][None,:],axis=1)
                equal=np.sum(b[ix,None]==b[ix][None,:],axis=1)
                probB=np.clip((alpha*len(ix)-higher)/equal,0,1)
                for eta in CUTS:
                    for j in range(3):
                        greater=probB[e[ix]>e[ix[j]]].sum();equal=probB[e[ix]==e[ix[j]]].sum()
                        if equal:cf[j]+=probB[j]*np.clip((eta*probB.sum()-greater)/equal,0,1)
            values['fractional_boundary'].extend(cf)
        for key,vals in values.items():alternatives.append(dict(minimum_base_metals=m,method=key,rho=cor6(np.array(vals),y),**{name:v for name,v in zip(names,vals)}))
    pd.DataFrame(alternatives).to_csv(HERE/'finite_size_alternatives.csv',index=False)
    disc=[]
    for survivors in range(1,7):
        for rank in range(1,survivors+1):
            q=(rank-.5)/survivors
            disc.append(dict(survivors=survivors,rank=rank,midrank_fraction=q,eta_grid_points_selecting=int(np.sum(q<=CUTS)),conditional_selection_fraction=float(np.mean(q<=CUTS))))
    pd.DataFrame(disc).to_csv(HERE/'small_pool_discretisation.csv',index=False)
    # All-order descriptive stability uses 200 pool replicates per order and retained fraction.
    general=[]
    for n,g0 in pool.groupby('n_metals'):
        b=g0.B_raw.round(8).to_numpy();e=g0.EFA_raw.round(8).to_numpy();orig=all_counts(b,e)
        tested_sizes=set()
        for frac in [.1,.25,.5,.75,.9]:
            size=max(3,round(len(g0)*frac));v=[]
            if size in tested_sizes:
                # Advance the established random stream without repeating a size condition.
                for rep in range(200):rng.choice(len(g0),size,replace=False)
                continue
            tested_sizes.add(size)
            for rep in range(200):
                ix=rng.choice(len(g0),size,replace=False);a=all_counts(b[ix],e[ix]);z=orig[ix];k=max(1,math.ceil(.1*size));ta=a>=np.sort(a)[-k];tz=z>=np.sort(z)[-k]
                # Ties at the boundary are included and their selected count is recorded.
                v.append(dict(order=n,fraction=frac,size=size,replicate=rep,rho=float(spearmanr(a,z).statistic) if np.ptp(a) and np.ptp(z) else np.nan,jaccard=float(np.sum(ta&tz)/np.sum(ta|tz)),top_recovery=float(np.sum(ta&tz)/np.sum(tz)),zero_fraction=float(np.mean(a==0)),top_budget=int(ta.sum()),mean_abs_frequency_shift=float(np.mean(abs(a-z))/1600)))
            general.extend(v)
        print('general order',n,flush=True)
    pd.DataFrame(general).to_csv(HERE/'all_order_pool_stability.csv',index=False)
    (HERE/'execution_seconds.txt').write_text(str(time.perf_counter()-start))
    print('DONE seconds',time.perf_counter()-start,flush=True)

if __name__=='__main__':main()
