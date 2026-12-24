"""Exact shortlist mixtures and fractional-tail CVaR for saved MCDM score draws."""
from pathlib import Path
import sys,json,time,argparse
import numpy as np,pandas as pd
from scipy.stats import rankdata
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parent;OUT=BASE/'06_uncertainty_propagation'
sys.path.insert(0,str(ROOT/'08_uncertainty_and_robustness'));from uncertainty_budgets import subset_values,subset_mixture,wquant
sys.path.insert(0,str(ROOT));from budget_engine import masks,choose

def cvar(values,weights,alpha):
    """Average upper-tail loss, splitting boundary probability mass exactly."""
    ix=np.argsort(values)[::-1];v=np.asarray(values)[ix];w=np.asarray(weights)[ix]
    mass=(1-alpha)*w.sum();before=np.r_[0.,np.cumsum(w)[:-1]]
    take=np.minimum(w,np.maximum(mass-before,0))
    assert np.isclose(take.sum(),mass,rtol=0,atol=1e-10)
    return float(take@v/mass)

def hv_values(retention,evenness):
    n=len(retention);result=np.zeros(1<<n)
    order=np.argsort(retention)[::-1]
    for mask in range(1,1<<n):
        ymax=0.;total=0.
        for i in order:
            if mask&(1<<i) and evenness[i]>ymax:
                total+=retention[i]*(evenness[i]-ymax);ymax=evenness[i]
        result[mask]=total
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',nargs='+');args=ap.parse_args()
    t=time.perf_counter();master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
    defs={'complete_vector_9':master.same_scope_complete_vector_available.astype(bool),'Y_free_complete_6':master.same_scope_complete_vector_available.astype(bool)&master.Y_present.eq(0),'new_6':master.this_work.astype(bool),'evenness_11':master.N_eff_over_n.notna()}
    def prior(path):
        if args.sources and path.exists():
            frame=pd.read_csv(path,float_precision='round_trip')
            return frame[~frame.source.isin(args.sources)].to_dict('records')
        return []
    summary=prior(OUT/'mcdm_uncertainty_budget_performance.csv')
    paired=prior(BASE/'12_statistical_comparisons/paired_uncertainty_differences.csv')
    membership=prior(OUT/'mcdm_selection_inclusion.csv')
    ranks=prior(OUT/'mcdm_measured_rank_variability.csv')
    hvrows=prior(OUT/'experimental_hypervolume_uncertainty.csv')
    for file in sorted(OUT.glob('*_measured_scores.npz')):
        source=file.name.removesuffix('_measured_scores.npz')
        if args.sources and source not in args.sources:continue
        with np.load(file,allow_pickle=False) as saved:
            scores=saved['scores'];methods=saved['methods'].tolist();det=saved['deterministic'];np.testing.assert_array_equal(saved['record_ids'],master.record_id.astype(str))
        joint=methods.index('Joint index')
        for name,use in defs.items():
            frame=master[use];ids=frame.index.to_numpy();n=len(frame);s=scores[:,:,ids]
            srank=rankdata(-s,axis=2,method='average')
            above=rankdata(-s,axis=2,method='min')-1
            ntied=rankdata(-s,axis=2,method='max')-above
            for j,method in enumerate(methods):
                for k,rid in enumerate(frame.record_id):ranks.append(dict(source=source,cohort=name,method=method,record_id=rid,mean_rank=srank[:,j,k].mean(),rank_sd=srank[:,j,k].std(ddof=1),rank_p05=np.quantile(srank[:,j,k],.05),rank_p95=np.quantile(srank[:,j,k],.95)))
            for endpoint in (['N_eff_over_n'] if name=='evenness_11' else ['r_min','N_eff_over_n']):
                y=frame[endpoint].to_numpy(float);bits,card,val=subset_values(y)
                mix,expected=subset_mixture(s,bits,card,val[:,0])
                np.savez_compressed(OUT/f'expected_{source}_{name}_{endpoint}.npz',expected=expected,methods=np.array(methods))
                for j,method in enumerate(methods):
                    for k in range(1,n+1):
                        allowed=bits[card==k];w=mix[j,allowed];np.testing.assert_allclose(w.sum(),1,atol=1e-10,rtol=0)
                        means=val[allowed,0];oracle=np.sort(y)[-k:].mean();regret=np.maximum(oracle-means,0)
                        optimal=np.isclose(means,oracle,atol=1e-12,rtol=0)
                        entry=dict(source=source,cohort=name,endpoint=endpoint,method=method,k=k,n=n,draws=len(s),expected_mean=float(w@means),median_mean=wquant(means,w,.5),performance_p05=wquant(means,w,.05),performance_p95=wquant(means,w,.95),expected_regret=float(w@regret),regret_median=wquant(regret,w,.5),regret_p95=wquant(regret,w,.95),worst_observed_regret=float(regret[w>1e-14].max()),CVaR90=cvar(regret,w,.9),CVaR95=cvar(regret,w,.95),optimal_shortlist_probability=float(w@optimal),expected_worst_retained=float(w@val[allowed,1]))
                        if endpoint=='r_min':
                            for floor in [.10,.25,.50]:entry['probability_all_retention_ge_'+str(floor)]=float(w@(val[allowed,1]>=floor))
                        summary.append(entry)
                        selected=choose(masks(n,k),det[j,ids]);base=selected.mean(0)
                        pmem=np.array([float(w@((allowed&(1<<i))!=0)) for i in range(n)])
                        minexchange=float(abs(pmem-base).sum()/2)
                        alloc=np.clip((k-above[:,j,:])/ntied[:,j,:],0,1)
                        np.testing.assert_allclose(alloc.mean(0),pmem,rtol=0,atol=1e-10)
                        meanexchange=float(np.abs(alloc-base).sum(axis=1).mean()/2)
                        tieindependent=float(k-np.mean(alloc@base))
                        for i,rid in enumerate(frame.record_id):membership.append(dict(source=source,cohort=name,endpoint=endpoint,method=method,k=k,record_id=rid,inclusion_frequency=pmem[i],minimum_mean_exchange_mass=minexchange,mean_minimum_exchange_mass=meanexchange,expected_exchange_mass_independent_ties=tieindependent))
                        if j!=joint:
                            delta=expected[:,joint,k-1]-expected[:,j,k-1]
                            paired.append(dict(source=source,cohort=name,endpoint=endpoint,comparator=method,k=k,draws=len(delta),mean_difference=delta.mean(),median_difference=np.median(delta),p05_difference=np.quantile(delta,.05),p95_difference=np.quantile(delta,.95),fraction_joint_greater=np.mean(delta>1e-12),fraction_equal=np.mean(abs(delta)<=1e-12),fraction_joint_lower=np.mean(delta<-1e-12)))
                if endpoint=='r_min' and name!='evenness_11':
                    hv=hv_values(frame.r_min.to_numpy(),frame.N_eff_over_n.to_numpy())
                    for j,method in enumerate(methods):
                        for k in range(1,n+1):
                            allowed=bits[card==k];w=mix[j,allowed];values=hv[allowed];best=values.max();regret=best-values
                            hvrows.append(dict(source=source,cohort=name,method=method,k=k,n=n,draws=len(s),expected_experimental_HV=float(w@values),performance_HV_p05=wquant(values,w,.05),performance_HV_p95=wquant(values,w,.95),oracle_HV=best,expected_HV_regret=float(w@regret),HV_CVaR90=cvar(regret,w,.9),HV_CVaR95=cvar(regret,w,.95),HV_optimal_probability=float(w@np.isclose(values,best,atol=1e-12,rtol=0)),reference_retention=0,reference_evenness=0))
            print(source,name,'seconds',round(time.perf_counter()-t,1),flush=True)
        pd.DataFrame(summary).to_csv(OUT/'mcdm_uncertainty_budget_performance.csv',index=False)
        pd.DataFrame(paired).to_csv(BASE/'12_statistical_comparisons/paired_uncertainty_differences.csv',index=False)
        pd.DataFrame(membership).to_csv(OUT/'mcdm_selection_inclusion.csv',index=False)
        pd.DataFrame(ranks).to_csv(OUT/'mcdm_measured_rank_variability.csv',index=False)
        pd.DataFrame(hvrows).to_csv(OUT/'experimental_hypervolume_uncertainty.csv',index=False)
    elapsed=time.perf_counter()-t
    log=OUT/'analysis_invocations.json'
    history=json.loads(log.read_text()) if log.exists() else []
    history.append(dict(sources=args.sources or 'all',seconds=elapsed))
    log.write_text(json.dumps(history,indent=2))
    if not args.sources:(OUT/'analysis_seconds.txt').write_text(str(elapsed))
    print('MCDM uncertainty analysis complete',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
