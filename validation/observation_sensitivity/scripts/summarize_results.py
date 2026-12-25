"""Summarize paired differences, common-budget influence and ranks without fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from loco_engine import distribution
R=Path(__file__).resolve().parents[1]
J='Joint-selection index'

def main():
 a=pd.read_csv(R/'06_paired_comparisons/aggregate_metrics.csv',float_precision='round_trip')
 s=pd.read_csv(R/'01_input_inventory/scenarios.csv');defs=pd.read_csv(R/'01_input_inventory/method_definitions.csv');primary=defs.loc[defs.role.eq('primary'),'method'].tolist()
 rows=[];influence=[];common_distributions=[]
 for keys,g in a.groupby(['cohort','mode','endpoint','metric'],sort=False):
  cohort,mode,endpoint,metric=keys;p=g.pivot(index='omitted',columns='method',values='value');sign=-1 if metric=='budget_average_regret' else 1;scale=100 if metric in ['precision_at3','exact_at3'] else 1
  gaps=(p[J].to_numpy()[:,None]-p.to_numpy())*sign*scale;gg=pd.DataFrame(gaps,index=p.index,columns=p.columns)
  if cohort=='Wang_source_three':continue
  for m in p.columns:
   if m==J:continue
   v=gg.loc[gg.index!='NONE',m];base=gg.loc['NONE',m];diff=v-base;imax=diff.abs().idxmax()
   rows.append(dict(cohort=cohort,mode=mode,endpoint=endpoint,metric=metric,comparator=m,role='primary' if m in primary else 'diagnostic',units='percentage points' if scale==100 else 'dimensionless',full_cohort_gap=base,loco_mean=v.mean(),loco_median=v.median(),loco_min=v.min(),loco_max=v.max(),wins=int((v>1e-12).sum()),ties=int((abs(v)<=1e-12).sum()),losses=int((v< -1e-12).sum()),most_influential_omission=imax,maximum_absolute_change=float(abs(diff[imax])),gap_after_influential_omission=v[imax]))
   for omit,val in v.items():influence.append(dict(cohort=cohort,mode=mode,endpoint=endpoint,metric=metric,comparator=m,omitted=omit,loco_gap=val,full_cohort_gap=base,change_from_full=val-base,units='percentage points' if scale==100 else 'dimensionless'))
 pd.DataFrame(rows).to_csv(R/'06_paired_comparisons/loco_summary.csv',index=False)
 # Full and omitted cohorts must use the same budget range when measuring influence.
 common=[]
 for keys,g in s.groupby(['cohort','mode'],sort=False):
  cohort,mode=keys
  if cohort=='Wang_source_three':continue
  full=np.load(R/g.loc[g.omitted.eq('NONE'),'path'].iloc[0]);methods=full['methods'].tolist();joint=methods.index(J)
  for _,case in g.loc[g.omitted.ne('NONE')].iterrows():
   z=np.load(R/case.path);K=len(z['budgets']);bf=full['metrics'][:,:,:K];om=z['metrics']
   for q,metric in [(2,'budget_average_mean'),(3,'budget_average_regret')]:
    b=bf[:,:,:,:,q].mean(2);v=om[:,:,:,:,q].mean(2);sign=1 if q==2 else -1
    for j,m in enumerate(methods):
     if m==J:continue
     bg=sign*(b[:,joint]-b[:,j]);vg=sign*(v[:,joint]-v[:,j]);change=vg-bg
     for e,endpoint in enumerate(z['endpoints']):
      common.append(dict(cohort=cohort,mode=mode,omitted=case.omitted,comparator=m,endpoint=endpoint,metric=metric,common_k_min=1,common_k_max=K,full_common_gap=bg[:,e].mean(),loco_gap=vg[:,e].mean(),change_from_full_common=change[:,e].mean()))
     for seed in ['all',11,23,42,71,101]:
      use=np.ones(5000,bool) if seed=='all' else z['sampling_seed']==seed
      for kind,x in [('full_common_gap',bg),('loco_gap',vg),('change_from_full_common',change)]:
       ds=distribution(x[use])
       for e,endpoint in enumerate(z['endpoints']):common_distributions.append(dict(cohort=cohort,mode=mode,omitted=case.omitted,comparator=m,endpoint=endpoint,metric=metric,common_k_max=K,quantity=kind,sampling_seed=str(seed),**{k:float(v[e]) for k,v in ds.items()}))
 pd.DataFrame(common).to_csv(R/'06_paired_comparisons/common_budget_influence.csv',index=False)
 pd.DataFrame(common_distributions).to_csv(R/'06_paired_comparisons/common_budget_paired_distributions.csv',index=False)
 pd.DataFrame(influence).to_csv(R/'06_paired_comparisons/composition_influence.csv',index=False)
 ranks=pd.read_csv(R/'07_rank_stability/scenario_method_ranks.csv');rr=[]
 for keys,g in ranks.groupby(['cohort','mode','endpoint','metric','ranking_scope','method'],sort=False):
  b=g[g.omitted.eq('NONE')];o=g[g.omitted.ne('NONE')]
  if o.empty:continue
  rr.append(dict(zip(['cohort','mode','endpoint','metric','ranking_scope','method'],keys),full_cohort_rank=b['rank'].iloc[0],mean_loco_rank=o['rank'].mean(),median_loco_rank=o['rank'].median(),best_rank=o['rank'].min(),worst_rank=o['rank'].max(),outright_first=int(o.outright_first.sum()),tied_first=int(o.first_place_tied.sum()),top3=int(o.top3.sum()),omissions=len(o)))
 pd.DataFrame(rr).to_csv(R/'07_rank_stability/rank_stability_summary.csv',index=False)
 # Correlations and concordance are deterministic, distinct from dropout summaries.
 c=pd.read_csv(R/'08_correlation_sensitivity/deterministic_associations.csv');cr=[];crs=[]
 for keys,g in c.groupby(['cohort','mode','endpoint','pair_scope'],sort=False):
  for metric in ['spearman','kendall_tau_b','concordance']:
   p=g.pivot(index='omitted',columns='method',values=metric)
   for m in p.columns:
    if m==J:continue
    d=p[J]-p[m]
    for omit,val in d.items():cr.append(dict(zip(['cohort','mode','endpoint','pair_scope'],keys),comparator=m,metric=metric,omitted=omit,gap=val))
    o=d[d.index!='NONE'].dropna()
    if len(o):crs.append(dict(zip(['cohort','mode','endpoint','pair_scope'],keys),comparator=m,metric=metric,full_gap=d.loc['NONE'],loco_mean=o.mean(),loco_median=o.median(),loco_min=o.min(),loco_max=o.max(),wins=int((o>1e-12).sum()),ties=int((abs(o)<=1e-12).sum()),losses=int((o< -1e-12).sum())))
 pd.DataFrame(cr).to_csv(R/'08_correlation_sensitivity/paired_association_differences.csv',index=False)
 pd.DataFrame(crs).to_csv(R/'08_correlation_sensitivity/association_loco_summary.csv',index=False)
 # Exact shortlist weight equivalence, all draws/budgets/omissions, not rounded scores.
 equivalence=[];cache=np.load(R/'01_input_inventory/frozen_measured_priorities.npz');methods=cache['methods'].tolist();ids=cache['record_ids'].tolist()
 for left,right in [('Geometric mean','WPM implementation diagnostic'),('Chebyshev','Minimum percentile diagnostic')]:
  for _,case in s[s['mode'].eq('numerical')].iterrows():
   remain=json.loads(case.records_json);ix=[ids.index(i) for i in remain];l=cache['scores'][:,methods.index(left),ix];r=cache['scores'][:,methods.index(right),ix];different=0;maximum=0.
   for k in range(1,len(ix)):
    weights=[]
    for v in [l,r]:
     threshold=np.sort(v,axis=1)[:,-k,None];hi=v>threshold;tie=v==threshold;w=hi+tie*((k-hi.sum(1))/tie.sum(1))[:,None];weights.append(w)
    z=abs(weights[0]-weights[1]);different+=int(np.any(z>1e-12,axis=1).sum());maximum=max(maximum,float(z.max()))
   equivalence.append(dict(cohort=case.cohort,omitted=case.omitted,left=left,right=right,draw_budget_events=5000*(len(ix)-1),different_shortlist_events=different,max_inclusion_difference=maximum))
 pd.DataFrame(equivalence).to_csv(R/'15_tests/method_shortlist_equivalence.csv',index=False)
 print('Paired summaries, common-budget influence, association differences and exact shortlist equivalence saved.')

if __name__=='__main__':main()
