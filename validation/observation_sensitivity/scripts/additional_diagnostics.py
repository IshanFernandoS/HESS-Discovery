"""Within-order deterministic associations and budget/source diagnostics."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import spearmanr,kendalltau
R=Path(__file__).resolve().parents[1];J='Joint-selection index'

def main():
 z=np.load(R/'01_input_inventory/frozen_measured_priorities.npz');methods=z['methods'].tolist();ids=z['record_ids'].tolist();f=pd.read_csv(R/'01_input_inventory/original_nine_records.csv',float_precision='round_trip').set_index('record_id');sc=pd.read_csv(R/'01_input_inventory/scenarios.csv');rows=[]
 for case in sc.itertuples():
  members=json.loads(case.records_json);g=f.loc[members]
  for order,h in g.groupby('n_metals'):
   if len(h)<2:continue
   ix=[ids.index(i) for i in h.index];y=h[['r_min','N_eff_over_n']].to_numpy()
   if case.mode=='Y_tied':y[h.Y_present.to_numpy().astype(bool),0]=0
   for e,ep in enumerate(['r_min','N_eff_over_n']):
    for m,name in enumerate(methods):
     v=z['deterministic'][m,ix];constant=np.ptp(v)==0 or np.ptp(y[:,e])==0
     rows.append(dict(cohort=case.cohort,mode=case.mode,omitted=case.omitted,order=order,n=len(h),endpoint=ep,method=name,spearman=np.nan if constant else spearmanr(v,y[:,e]).statistic,kendall_tau_b=np.nan if constant else kendalltau(v,y[:,e]).statistic,undefined_reason='constant score or outcome' if constant else ''))
 d=pd.DataFrame(rows);d.to_csv(R/'08_correlation_sensitivity/within_order_associations.csv',index=False)
 paired=[]
 for keys,g in d.groupby(['cohort','mode','omitted','order','endpoint']):
  p=g.set_index('method')
  for m in methods:
   if m==J:continue
   paired.append(dict(zip(['cohort','mode','omitted','order','endpoint'],keys),comparator=m,n=int(p.loc[m,'n']),delta_spearman=p.loc[J,'spearman']-p.loc[m,'spearman'],delta_kendall=p.loc[J,'kendall_tau_b']-p.loc[m,'kendall_tau_b']))
 pd.DataFrame(paired).to_csv(R/'08_correlation_sensitivity/within_order_paired_associations.csv',index=False)
 # Pairwise budget gaps; provides exact winning/losing budgets for all comparisons.
 a=pd.read_csv(R/'06_paired_comparisons/per_budget_metrics.csv');rows=[]
 for keys,g in a.groupby(['cohort','mode','omitted','endpoint','k','metric'],sort=False):
  p=g.set_index('method')['mean'];scale=100 if keys[-1] in ['precision','exact_recovery'] else 1;sign=-1 if keys[-1]=='regret' else 1
  for m,v in p.items():
   if m==J:continue
   delta=(p[J]-v)*scale*sign;rows.append(dict(zip(['cohort','mode','omitted','endpoint','k','metric'],keys),comparator=m,gap=delta,units='percentage points' if scale==100 else 'dimensionless',direction='joint' if delta>1e-12 else 'comparator' if delta< -1e-12 else 'tie'))
 pd.DataFrame(rows).to_csv(R/'06_paired_comparisons/per_budget_paired_gaps.csv',index=False)
 source=a[(a.cohort.isin(['C_new_six','Wang_source_three']))&(a['mode']=='numerical')&(a.omitted=='NONE')];source.to_csv(R/'09_source_sensitivity/source_only_per_budget.csv',index=False)
 # Empirical tie rates are measured directly in the unchanged archived priorities.
 ties=[]
 for m,name in enumerate(methods):
  s=np.sort(z['scores'][:,m],axis=1);ties.append(dict(method=name,draws_with_any_computational_score_tie=int(np.any(np.diff(s,axis=1)==0,axis=1).sum()),total_draws=5000,deterministic_tied_pairs=int(sum(z['deterministic'][m,i]==z['deterministic'][m,j] for i in range(9) for j in range(i+1,9)))))
 pd.DataFrame(ties).to_csv(R/'15_tests/score_tie_counts.csv',index=False)
 oracles=pd.read_csv(R/'06_paired_comparisons/oracle_memberships.csv');oracles=oracles[oracles['mode'].eq('numerical')&oracles.k.eq(3)];identity=[]
 for (cohort,omitted),g in oracles.groupby(['cohort','omitted']):
  endpoints={e:sorted(h.loc[h.oracle_inclusion_weight>0,'record_id'].tolist()) for e,h in g.groupby('endpoint')}
  identity.append(dict(cohort=cohort,omitted=omitted,retention_oracle='; '.join(endpoints['r_min']),evenness_oracle='; '.join(endpoints['N_eff_over_n']),same_identity=endpoints['r_min']==endpoints['N_eff_over_n']))
 pd.DataFrame(identity).to_csv(R/'15_tests/top_three_oracle_identities.csv',index=False)
 assert all(v['same_identity'] for v in identity if v['cohort']=='A_nine')
 print('Within-order associations, per-budget paired gaps and separate source diagnostics saved.')

if __name__=='__main__':main()
