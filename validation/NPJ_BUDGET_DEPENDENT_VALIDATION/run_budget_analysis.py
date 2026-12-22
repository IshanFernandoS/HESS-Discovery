"""Exact measured-cohort synthesis budget metrics and tied-shortlist enumeration."""
from pathlib import Path
import json,sys,math,hashlib,time,argparse
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr,kendalltau
from budget_engine import feasible,choose,stats,oracle_weights,ndcg
R=Path(__file__).resolve().parent
def dcg_subset(score,y):
 order=np.argsort(-score,kind='stable');s=score[order];v=y[order];w=1/np.log2(np.arange(len(v))+2);out=0.;start=0
 while start<len(v):
  end=start+1
  while end<len(v) and s[end]==s[start]:end+=1
  out+=v[start:end].mean()*w[start:end].sum();start=end
 return out
def main():
 started=time.perf_counter()
 parser=argparse.ArgumentParser()
 parser.add_argument('--scores',type=Path,default=R/'01_screening_methods/candidate_scores.csv')
 parser.add_argument('--output',type=Path,default=R)
 options=parser.parse_args();O=options.output
 for folder in ['03_budget_performance','04_recovery_and_regret','05_ndcg_and_pairwise','06_depletion_avoidance','10_statistical_comparisons','14_reproducibility']:(O/folder).mkdir(parents=True,exist_ok=True)
 master=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv')
 cohorts=json.loads((R/'02_experimental_endpoints/cohorts.json').read_text())
 scores=pd.read_csv(options.scores,float_precision='round_trip').set_index('Composition')
 # Preserve the 26 frozen comparisons. Resolve arithmetic noise only in added MCDM scores.
 frozen_columns=set(pd.read_csv(R/'01_screening_methods/candidate_scores.csv',nrows=0).columns)
 added_mcdm=[c for c in scores.columns if c not in frozen_columns]
 if added_mcdm:scores.loc[:,added_mcdm]=scores[added_mcdm].round(12)
 (O/'14_reproducibility/downstream_score_precision.json').write_text(json.dumps(dict(MCDM_decimal_places=12,rounded_columns=added_mcdm,frozen_columns_untouched=[c for c in scores.columns if c in frozen_columns],interpretation='Only downstream score comparisons are rounded. The candidate CSV and all frozen scientific values are preserved.'),indent=2))
 methods=[x for x in scores.columns if x!='n_metals']
 rows=[];member=[];depletion=[];budgetmap=[];associations=[]
 for cohort,ids in cohorts.items():
  if isinstance(ids,dict):ids=ids['record_ids']
  frame=master[master.record_id.isin(ids)].copy()
  # Chemistry-level aggregation averages published report endpoints transparently.
  if cohort.startswith('I_'):
   nums=frame.select_dtypes(include=[np.number]).columns
   aggregate=frame.groupby('Composition')[list(nums)].mean()
   text=frame.groupby('Composition')[[c for c in frame if c not in nums and c!='Composition']].first()
   frame=text.join(aggregate).reset_index()
  n=len(frame)
  if n<1:continue
  for fraction in [.1,.2,.25,.3,.4,.5,.6,.7,.8,.9,1.]:budgetmap.append(dict(cohort=cohort,N=n,fraction=fraction,k=math.ceil(n*fraction),rounding='ceiling;duplicate k evaluated once'))
  sg=scores.loc[frame.Composition]
  available={'retention':'r_min','evenness':'N_eff_over_n'}
  for endpoint,column in available.items():
   good=frame[column].notna().to_numpy()
   if not good.all():
    ff=frame.loc[good].copy();ss=sg.loc[good].copy()
   else:ff,ss=frame.copy(),sg.copy()
   if len(ff)<1:continue
   N=len(ff);y=ff[column].to_numpy(float)
   # Original ranking, including extensive cutoff ties, remains a frozen input.
   for method in methods:
    val=ss[method].to_numpy(float)
    if not np.isfinite(val).all():continue
    associations.append(dict(cohort=cohort,endpoint=endpoint,method=method,n=N,rho=spearmanr(val,y).statistic if N>1 and np.ptp(val)>0 and np.ptp(y)>0 else np.nan,tau=kendalltau(val,y).statistic if N>1 else np.nan))
   for scenario in ['unrestricted','order_balanced','source_balanced','unique_chemistry']:
    for k in range(1,N+1):
     z=feasible(ff,k,scenario)
     if not len(z):continue
     oracle,wopt=oracle_weights(z,y);optstats=stats(oracle,y);randomstats=stats(z,y)
     gains=np.sort(np.stack([y[m.astype(bool)] for m in z]),axis=1)[:,::-1]
     ideal_dcg=float((gains/(np.log2(np.arange(k)+2))).sum(1).max())
     zmetrics={}
     for method in [*methods,'Random','Oracle']:
      val=np.zeros(N) if method=='Random' else y if method=='Oracle' else ss[method].to_numpy(float)
      if not np.isfinite(val).all():continue
      selected=z if method=='Random' else oracle if method=='Oracle' else choose(z,val)
      metrics=stats(selected,y);w=selected.mean(0)
      regret=optstats['mean']-metrics['mean'];den=optstats['mean']-randomstats['mean']
      probability_optimal=float(np.mean(np.isclose(selected@y,(oracle@y)[0],rtol=0,atol=1e-12)))
      DCG=np.mean([dcg_subset(val[m.astype(bool)],y[m.astype(bool)]) for m in selected])
      rec=float(w@wopt/k)
      randomrec=float(z.mean(0)@wopt/k)
      row=dict(cohort=cohort,endpoint=endpoint,scenario=scenario,N=N,k=k,fraction=k/N,method=method,tie_resolutions=len(selected),feasible_subsets=len(z),**metrics,oracle_mean=optstats['mean'],random_mean=randomstats['mean'],regret=max(0,regret),normalized_regret=regret/den if den>1e-14 else np.nan,worst_regret=optstats['worst']-metrics['worst'],best_regret=optstats['best']-metrics['best'],recovery=rec,missed_optimal=k*(1-rec),random_recovery=randomrec,enrichment=rec/randomrec if randomrec>0 else np.nan,NDCG=DCG/ideal_dcg if ideal_dcg>0 else np.nan,probability_zero_regret=probability_optimal,probability_any_best=float(((selected@(y==y.max()))>0).mean()),expected_optimal_top1_membership=float(w@(y==y.max())/(y==y.max()).sum()))
      rows.append(row)
      for i,x in ff.reset_index(drop=True).iterrows():
       if w[i]>0:member.append(dict(cohort=cohort,endpoint=endpoint,scenario=scenario,k=k,method=method,record_id=x.record_id,Composition=x.Composition,sample=x['sample'],outcome=y[i],membership=w[i]))
      # Cr-specific ratios support one-sided depletion evidence, not a pass on complete-vector criteria.
      if endpoint=='retention' and not ff.endpoint_classification.eq('complete_vector_minimum').all():continue
      thresholds=[.05,.1,.2,.25,.5,.75] if endpoint=='retention' else [.90,.95,.975,.99]
      for cut in thresholds:
       bad=y<cut;nbad=selected@bad;tp=k-nbad;totalgood=(~bad).sum()
       precision=float(np.mean(tp/k));recall=float(np.mean(tp/totalgood)) if totalgood else np.nan
       random_precision=float(1-np.mean(z@bad)/k)
       depletion.append(dict(cohort=cohort,endpoint=endpoint,scenario=scenario,k=k,method=method,threshold=cut,mean_depleted_count=nbad.mean(),depleted_fraction=nbad.mean()/k,probability_any_depleted=(nbad>0).mean(),depletion_free_fraction=(nbad==0).mean(),precision=precision,recall=recall,F1=2*precision*recall/(precision+recall) if precision+recall>0 else np.nan,acceptable_enrichment=precision/random_precision if random_precision>0 else np.nan))
   print('completed',cohort,endpoint,N,round(time.perf_counter()-started,1),flush=True)
 result=pd.DataFrame(rows);result.to_csv(O/'03_budget_performance/all_budget_metrics.csv',index=False)
 pd.DataFrame(member).to_csv(O/'03_budget_performance/selected_memberships.csv.gz',index=False)
 pd.DataFrame(depletion).to_csv(O/'06_depletion_avoidance/depletion_metrics.csv',index=False)
 pd.DataFrame(budgetmap).to_csv(O/'03_budget_performance/fractional_budget_map.csv',index=False)
 pd.DataFrame(associations).to_csv(O/'05_ndcg_and_pairwise/endpoint_associations.csv',index=False)
 auc=[]
 for key,g in result.groupby(['cohort','endpoint','scenario','method']):
  g=g.sort_values('k');x=g.fraction.to_numpy();length=x[-1]-x[0]
  d=dict(zip(['cohort','endpoint','scenario','method'],key),N=g.N.iloc[0],nontrivial_budgets=int((g.k<g.N).sum()),zero_expected_regret_nontrivial=int(((g.k<g.N)&(g.regret<1e-12)).sum()),early_mean=g[g.k<=3]['mean'].mean(),mean_regret_nontrivial=g[g.k<g.N].regret.mean())
  for field in ['mean','regret','recovery','NDCG']:
   d['AUC_'+field]=np.trapezoid(g[field],x)/length if length>0 else np.nan
  d['AUC_cumulative_outcome']=np.trapezoid(g['mean']*g.k,x)/length if length>0 else np.nan
  auc.append(d)
 auc=pd.DataFrame(auc)
 for key,g in auc.groupby(['cohort','endpoint','scenario']):
  random=g[g.method=='Random'].AUC_mean.iloc[0];oracle=g[g.method=='Oracle'].AUC_mean.iloc[0]
  auc.loc[g.index,'normalized_excess_AUC']=(g.AUC_mean-random)/(oracle-random) if oracle-random>1e-14 else np.nan
 auc.to_csv(O/'04_recovery_and_regret/integrated_performance.csv',index=False)
 # Principal practical method differences at every budget.
 comparison=[];principal=['Raw EFA','EFA percentile','Arithmetic mean','Geometric mean','Minimum percentile','Reversed sequence','Simultaneous intersection','EFA matched-budget frequency']
 for key,g in result.groupby(['cohort','endpoint','scenario','k']):
  if not (g.method=='Joint index').any():continue
  j=g[g.method=='Joint index'].iloc[0]
  for method in principal:
   h=g[g.method==method]
   if h.empty:continue
   h=h.iloc[0]
   comparison.append(dict(zip(['cohort','endpoint','scenario','k'],key),comparator=method,delta_mean=j['mean']-h['mean'],delta_regret=j.regret-h.regret,delta_recovery=j.recovery-h.recovery,delta_NDCG=j.NDCG-h.NDCG))
 pd.DataFrame(comparison).to_csv(O/'10_statistical_comparisons/paired_budget_differences.csv',index=False)
 (O/'14_reproducibility/core_runtime.json').write_text(json.dumps(dict(seconds=time.perf_counter()-started)))
if __name__=='__main__':main()
