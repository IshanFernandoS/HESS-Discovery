"""Propagate paired full-pool dropout through exact tie-aware experimental budgets."""
from pathlib import Path
from math import comb
import json,sys,time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from numba import njit
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from budget_engine import masks,choose,oracle_weights
OLD=ROOT.parent/'NPJ_COMPUTATIONAL_VALIDATION'
OUT=ROOT/'08_uncertainty_and_robustness'
METHODS=['Raw EFA','Joint index','Reversed sequence','Simultaneous intersection','EFA matched-budget frequency','Arithmetic mean','Minimum percentile','EFA threshold frequency','Geometric mean','EFA percentile','Basin support','Basin percentile']

@njit(cache=True)
def subset_mixture(scores,bitmasks,subsets,endpoint):
    nd,nm,n=scores.shape
    mixture=np.zeros((nm,1<<n))
    expected=np.empty((nd,nm,n))
    pascal=np.zeros((n+1,n+1),np.int64)
    for i in range(n+1):
        pascal[i,0]=1;pascal[i,i]=1
        for j in range(1,i):pascal[i,j]=pascal[i-1,j-1]+pascal[i-1,j]
    for draw in range(nd):
        for method in range(nm):
            vals=scores[draw,method]
            order=np.sort(vals)[::-1]
            for k in range(1,n+1):
                threshold=order[k-1];mand=0;allowed=0;above=0;ties=0
                for i in range(n):
                    if vals[i]>=threshold:allowed|=1<<i
                    if vals[i]>threshold:mand|=1<<i;above+=1
                    elif vals[i]==threshold:ties+=1
                prob=1./pascal[ties,k-above]
                value=0.
                for j in range(len(bitmasks)):
                    mask=bitmasks[j]
                    if subsets[j]==k and mask&mand==mand and mask&allowed==mask:
                        mixture[method,mask]+=prob/nd
                        value+=prob*endpoint[mask]
                expected[draw,method,k-1]=value
    return mixture,expected

def wquant(v,w,p):
    ix=np.argsort(v);v=v[ix];w=w[ix]
    return float(v[min(np.searchsorted(np.cumsum(w),p*w.sum()),len(v)-1)])

def get_scores(master):
    cache=OUT/'dropout_measured_scores.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['record_ids'],master.record_id.astype(str))
            np.testing.assert_array_equal(saved['methods'],METHODS)
            return saved['scores']
    from source_inputs.load_inputs import pool as load_pool,order_scores
    pool=load_pool()
    score=np.empty((5000,len(METHODS),len(master)))
    for n,g in pool.groupby('n_metals',sort=True):
        ids=master.index[master.n_metals.eq(n)].to_numpy()
        if not len(ids):continue
        pos=pd.Index(g.Composition).get_indexer(master.loc[ids,'Composition'])
        assert np.all(pos>=0)
        old=order_scores(int(n))
        for method in range(9):score[:,method,ids]=np.asarray(old[:,pos,method])
        efa=np.asarray(old[:,:,0],dtype=float)
        pct=1-(rankdata(-np.round(efa,8),axis=1,method='average')-.5)/len(g)
        score[:,9,ids]=pct[:,pos]
        score[:,10,ids]=g.B_raw.to_numpy()[pos]
        score[:,11,ids]=g.Filter1_percentile.to_numpy()[pos]
    assert np.isfinite(score).all()
    np.savez_compressed(cache,scores=score,methods=np.array(METHODS),record_ids=master.record_id.to_numpy(str))
    return score

def subset_values(y):
    n=len(y);bitmasks=np.arange(1,1<<n,dtype=np.int64)
    card=np.array([int(x).bit_count() for x in bitmasks])
    bymask=np.zeros((1<<n,4))
    for mask in bitmasks:
        a=y[np.array([bool(mask&(1<<i)) for i in range(n)])]
        bymask[mask]=a.mean(),a.min(),a.max(),a.sum()
    return bitmasks,card,bymask

def main():
    start=time.perf_counter()
    master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
    assert master.index.is_unique and len(master)==12
    score=get_scores(master)
    cohorts=json.loads((ROOT/'02_experimental_endpoints/cohorts.json').read_text())
    if isinstance(cohorts,list):raise ValueError('Expected cohort mapping')
    summaries=[];paired=[];membership=[];files=[]
    # Eligibility is defined from audited fields, independent of any observed score.
    defs={
        'complete_vector_9':master.same_scope_complete_vector_available.astype(bool),
        'Y_free_complete_6':master.same_scope_complete_vector_available.astype(bool)&master.Y_present.eq(0),
        'new_6':master.this_work.astype(bool),
        'evenness_11':master.N_eff_over_n.notna(),
        'Y_free_evenness_8':master.N_eff_over_n.notna()&master.Y_present.eq(0),
    }
    for name,use in defs.items():
        frame=master[use].copy();ids=frame.index.to_numpy();n=len(frame)
        endpoints=['r_min','N_eff_over_n']
        if name in ['evenness_11','Y_free_evenness_8']:endpoints=['N_eff_over_n']
        scores=score[:,:,ids]
        for endpoint in endpoints:
            y=frame[endpoint].to_numpy(float);assert np.isfinite(y).all()
            bits,card,values=subset_values(y)
            mixture,expected=subset_mixture(scores,bits,card,values[:,0])
            np.savez_compressed(OUT/f'draw_expected_{name}_{endpoint}.npz',expected=expected,methods=np.array(METHODS),record_ids=frame.record_id.to_numpy(str))
            for method,m in enumerate(METHODS):
                for k in range(1,n+1):
                    allowed=bits[card==k];w=mixture[method,allowed]
                    np.testing.assert_allclose(w.sum(),1,rtol=0,atol=1e-10)
                    oracle=np.sort(y)[-k:].mean();means=values[allowed,0];regret=oracle-means
                    best=y.max();bestmask=sum(1<<i for i in range(n) if np.isclose(y[i],best,atol=1e-12,rtol=0))
                    optimal=np.isclose(means,oracle,atol=1e-12,rtol=0)
                    entry=dict(cohort=name,endpoint=endpoint,method=m,k=k,n=n,dropout_draws=len(score),expected_mean=float(w@means),expected_worst=float(w@values[allowed,1]),expected_regret=float(w@regret),oracle_mean=oracle,optimal_shortlist_probability=float(w@optimal),zero_regret_probability=float(w@optimal),best_composition_probability=float(w@((allowed&bestmask)!=0)),mean_performance_p05=wquant(means,w,.05),mean_performance_median=wquant(means,w,.5),mean_performance_p95=wquant(means,w,.95),draw_expected_p05=float(np.quantile(expected[:,method,k-1],.05)),draw_expected_median=float(np.median(expected[:,method,k-1])),draw_expected_p95=float(np.quantile(expected[:,method,k-1],.95)),uncertainty_source='MC_dropout_fixed_checkpoint')
                    summaries.append(entry)
                    for i,rid in enumerate(frame.record_id):membership.append(dict(cohort=name,endpoint=endpoint,method=m,k=k,record_id=rid,inclusion_frequency=float(w@((allowed&(1<<i))!=0))))
            for m in range(len(METHODS)):
                if METHODS[m]=='Joint index':continue
                for k in range(1,n+1):
                    delta=expected[:,1,k-1]-expected[:,m,k-1]
                    paired.append(dict(cohort=name,endpoint=endpoint,comparator=METHODS[m],k=k,n=n,draws=len(delta),mean_delta=float(delta.mean()),median_delta=float(np.median(delta)),delta_p05=float(np.quantile(delta,.05)),delta_p95=float(np.quantile(delta,.95)),fraction_joint_greater=float(np.mean(delta>1e-12)),fraction_equal=float(np.mean(abs(delta)<=1e-12)),fraction_joint_lower=float(np.mean(delta<-1e-12)),comparison='paired drawwise tie-expected mean endpoint'))
            print(name,endpoint,n,flush=True)
    pd.DataFrame(summaries).to_csv(OUT/'dropout_budget_performance.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'dropout_paired_method_differences.csv',index=False)
    pd.DataFrame(membership).to_csv(OUT/'dropout_budget_inclusion.csv',index=False)
    (OUT/'execution_seconds.txt').write_text(str(time.perf_counter()-start))
    print('Completed seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
