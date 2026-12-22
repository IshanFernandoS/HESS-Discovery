"""Paired fixed-score budget contrasts under composition/source omissions and Y rank ties."""
from pathlib import Path
import sys,json,itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from budget_engine import masks,choose,stats,oracle_weights
OLD=ROOT.parent/'NPJ_COMPUTATIONAL_VALIDATION'
OUT=ROOT/'08_uncertainty_and_robustness';STAT=ROOT/'10_statistical_comparisons'
METHODS=['Joint index','Raw EFA','EFA percentile','Basin support','Basin percentile','EFA threshold frequency','EFA matched-budget frequency','Arithmetic mean','Geometric mean','Minimum percentile','Reversed sequence','Simultaneous intersection']

def values(frame,endpoint,method,k):
    y=frame[endpoint].to_numpy(float);z=masks(len(frame),k);choice=choose(z,frame[method])
    weights=choice.mean(axis=0);mu=float(weights@y/k);oracle=float(np.sort(y)[-k:].mean())
    best=y.max();bestrows=np.isclose(y,best,rtol=0,atol=1e-12)
    return dict(mean=mu,worst=stats(choice,y)['worst'],regret=oracle-mu,probability_best=float(np.mean(choice[:,bestrows].sum(axis=1)>0)),optimal_probability=float(np.mean(np.isclose(choice@y/k,oracle,rtol=0,atol=1e-12)))),weights

def main():
    frame=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
    scores=pd.read_csv(ROOT/'01_screening_methods/candidate_scores.csv',float_precision='round_trip').set_index('Composition')
    for m in METHODS:frame[m]=scores.loc[frame.Composition,m].to_numpy()
    subsets={
        'complete_vector_9':frame.same_scope_complete_vector_available.astype(bool),
        'Y_free_complete_6':frame.same_scope_complete_vector_available.astype(bool)&frame.Y_present.eq(0),
        'new_6':frame.this_work.astype(bool),
        'evenness_11':frame.N_eff_over_n.notna(),
        'pooled_12':np.ones(len(frame),bool),
    }
    for order in [8,9,10]:subsets[f'complete_order_{order}']=subsets['complete_vector_9']&frame.n_metals.eq(order)
    rows=[];summ=[];ties=[];contexts=[];randoms=[]
    for cohort,use in subsets.items():
        base=frame[use].copy()
        endpoints=['N_eff_over_n'] if cohort=='evenness_11' else ['r_min','N_eff_over_n']
        for endpoint in endpoints:
            g=base[base[endpoint].notna()].copy();n=len(g)
            versions=[('original','all',g)]
            for chem in sorted(g.Composition.unique()):versions.append(('leave_chemistry_out',chem,g[~g.Composition.eq(chem)].copy()))
            for src in sorted(g.dependency_group.unique()):versions.append(('leave_source_out',src,g[~g.dependency_group.eq(src)].copy()))
            agg=g.groupby('Composition',sort=False).agg({**{c:'mean' for c in [endpoint,*METHODS]},'dependency_group':lambda x:';'.join(sorted(set(x))), 'record_id':lambda x:';'.join(x.astype(str))}).reset_index()
            versions.append(('chemistry_aggregated','mean_report_endpoints',agg))
            contexts.append(dict(cohort=cohort,endpoint=endpoint,reports=n,unique_chemistries=g.Composition.nunique(),source_groups=g.dependency_group.nunique(),sources=';'.join(sorted(g.dependency_group.unique()))))
            for analysis,omitted,h in versions:
                if len(h)<2:continue
                for k in range(1,len(h)+1):
                    result={m:values(h,endpoint,m,k) for m in METHODS}
                    joint,jw=result['Joint index']
                    for m in METHODS:
                        met,w=result[m]
                        rows.append(dict(cohort=cohort,endpoint=endpoint,sensitivity=analysis,omitted=omitted,n=len(h),k=k,method=m,**met))
                        if m!='Joint index':
                            summ.append(dict(cohort=cohort,endpoint=endpoint,sensitivity=analysis,omitted=omitted,n=len(h),k=k,comparator=m,absolute_mean_difference=joint['mean']-met['mean'],relative_mean_difference=(joint['mean']/met['mean']-1) if met['mean'] else np.nan,worst_difference=joint['worst']-met['worst'],regret_difference=joint['regret']-met['regret'],best_probability_difference=joint['probability_best']-met['probability_best'],optimal_probability_difference=joint['optimal_probability']-met['optimal_probability'],minimum_shortlist_exchanges=float(abs(jw-w).sum()/2),expected_shortlist_exchanges_independent_ties=float(k-jw@w)))
                    if analysis=='original':
                        z=masks(len(h),k);v=z@h[endpoint].to_numpy()/k;oracle=v.max()
                        randoms.append(dict(cohort=cohort,endpoint=endpoint,k=k,n=len(h),number_uniform_random_shortlists=len(z),random_mean=v.mean(),random_mean_p05=np.quantile(v,.05),random_mean_median=np.median(v),random_mean_p95=np.quantile(v,.95),random_regret=oracle-v.mean()))
                        # The three near-background Y records are exchangeable in ordinal recovery only.
                        if endpoint=='r_min':
                            y=h.r_min.to_numpy();y_ordinal=y.copy()
                            nb=h.this_work.astype(bool).to_numpy() & h.Y_present.eq(1).to_numpy()
                            if nb.any():y_ordinal[nb]=y[nb].mean()
                            optimal,ow=oracle_weights(z,y_ordinal)
                            for m in METHODS:
                                sel=choose(z,h[m]);ts=sel@y_ordinal
                                ties.append(dict(cohort=cohort,method=m,k=k,n=len(h),near_background_records=int(nb.sum()),mean_retention_numeric_unchanged=float((sel@y/k).mean()),numeric_optimal_probability=float(np.mean(np.isclose(sel@y,(z@y).max(),atol=1e-12,rtol=0))),Y_tied_ordinal_optimal_probability=float(np.mean(np.isclose(ts,(z@y_ordinal).max(),atol=1e-12,rtol=0))),convention='Y records share ordinal outcome level; numerical endpoint means retain reported values'))
    pd.DataFrame(rows).to_csv(OUT/'fixed_score_sensitivity_performance.csv',index=False)
    d=pd.DataFrame(summ);d.to_csv(STAT/'robustness_paired_budget_differences.csv',index=False)
    pd.DataFrame(contexts).to_csv(STAT/'independence_counts.csv',index=False)
    pd.DataFrame(randoms).to_csv(STAT/'exact_random_shortlist_distributions.csv',index=False)
    pd.DataFrame(ties).to_csv(OUT/'near_background_ordinal_ties.csv',index=False)
    ranges=[]
    for key,g in d.groupby(['cohort','endpoint','sensitivity','comparator','k']):
        ranges.append(dict(zip(['cohort','endpoint','sensitivity','comparator','k'],key),conditions=len(g),mean_delta=g.absolute_mean_difference.mean(),minimum_delta=g.absolute_mean_difference.min(),maximum_delta=g.absolute_mean_difference.max(),joint_positive=int((g.absolute_mean_difference>1e-12).sum()),ties=int((abs(g.absolute_mean_difference)<=1e-12).sum()),joint_negative=int((g.absolute_mean_difference<-1e-12).sum())))
    pd.DataFrame(ranges).to_csv(STAT/'omission_sensitivity_ranges.csv',index=False)
    # Complete source-subset enumeration provides descriptive dependence sensitivity.
    source=[]
    for cohort in ['complete_vector_9','Y_free_complete_6','evenness_11']:
        h=frame[subsets[cohort]];groups=sorted(h.dependency_group.unique())
        for count in range(1,len(groups)+1):
            for keep in itertools.combinations(groups,count):
                g=h[h.dependency_group.isin(keep)]
                for endpoint in (['N_eff_over_n'] if cohort=='evenness_11' else ['r_min','N_eff_over_n']):
                    g2=g[g[endpoint].notna()]
                    if len(g2)<2:continue
                    for k in range(1,min(3,len(g2))+1):
                        joint=values(g2,endpoint,'Joint index',k)[0]
                        for m in ['Raw EFA','EFA percentile','Geometric mean','Minimum percentile']:
                            met=values(g2,endpoint,m,k)[0]
                            source.append(dict(cohort=cohort,endpoint=endpoint,sources_retained=';'.join(keep),source_groups=len(keep),n=len(g2),k=k,comparator=m,mean_endpoint_difference=joint['mean']-met['mean']))
    pd.DataFrame(source).to_csv(STAT/'exact_source_subset_sensitivity.csv',index=False)
    print('Fixed score robustness and paired statistics complete.',flush=True)
if __name__=='__main__':main()
