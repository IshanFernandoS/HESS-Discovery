from pathlib import Path
import json,numpy as np,pandas as pd
from budget_engine import feasible,choose,stats
R=Path(__file__).resolve().parent
def main():
 d=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv');co=json.loads((R/'02_experimental_endpoints/cohorts.json').read_text())
 s=pd.read_csv(R/'01_screening_methods/candidate_scores.csv').set_index('Composition')
 metrics={'r_min_closed':1,'mean_absolute_deviation':-1,'rms_deviation':-1,'TV_distance':-1,'second_lowest_retention':1,'mean_two_lowest_retention':1,'JS_divergence_nats':-1,'N_eff':1}
 for c in d.columns:
  if c.startswith('fraction_cations_above'):metrics[c]=1
 rows=[]
 for cohort in ['F_common_basis9','D_evenness_vectors11','C_Y_free_complete_retention6']:
  f=d[d.record_id.isin(co[cohort])].reset_index(drop=True)
  for metric,sign in metrics.items():
   g=f[f[metric].notna()].copy()
   if len(g)<1:continue
   y=g[metric].to_numpy();N=len(g)
   for k in range(1,N+1):
    z=feasible(g,k,'unrestricted');oracle=(z@(sign*y)).max()/k
    for method in s.columns.drop('n_metals'):
     val=s.loc[g.Composition,method].to_numpy()
     if not np.isfinite(val).all():continue
     q=choose(z,val);raw=stats(q,y)['mean']
     rows.append(dict(cohort=cohort,metric=metric,direction='higher' if sign==1 else 'lower',N=N,k=k,method=method,selected_mean=raw,regret=oracle-sign*raw))
 pd.DataFrame(rows).to_csv(R/'02_experimental_endpoints/secondary_budget_sensitivity.csv',index=False)
 # A Cr-specific value below a threshold certifies at least one depleted cation. A value above does not certify a complete minimum.
 rows=[]
 for r in d[d.endpoint_classification!='complete_vector_minimum'].itertuples():
  for t in [.05,.1,.2,.25,.5,.75]:
   rows.append(dict(record_id=r.record_id,Composition=r.Composition,source_ratio=r.r_min,threshold=t,at_least_one_depleted=bool(r.r_min<t),complete_minimum_acceptable_status='undetermined'))
 pd.DataFrame(rows).to_csv(R/'06_depletion_avoidance/Cr_specific_one_sided_evidence.csv',index=False)
if __name__=='__main__':main()
