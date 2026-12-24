"""Reaggregate all 66 displayed Table S33 values from archived numerical outputs."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]
def main():
 D=R/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION/16_MCDM_benchmarks/06_uncertainty_propagation'
 budget=pd.read_csv(D/'complete_vector_budget_performance.csv');budget=budget[budget.source.eq('EFA_only_equal_weights')]
 inclusion=pd.read_csv(D/'complete_vector_selection_inclusion.csv');inclusion=inclusion[inclusion.source.eq('EFA_only_equal_weights')&inclusion.cohort.eq('complete_vector_9')&inclusion.endpoint.eq('r_min')&inclusion.k.eq(3)]
 master=pd.read_csv(R/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION/02_experimental_endpoints/master_observations.csv');g=master[master.same_scope_complete_vector_available.astype(bool)];oracle=set(g.nlargest(3,'r_min').record_id)
 reference=pd.read_csv(R/'docs/table_S33_reported_values.csv');rows=[]
 for _,ref in reference.iterrows():
  method=ref.archive_method;x=inclusion[inclusion.method.eq(method)]
  actual={'precision3_percent':100*x.loc[x.record_id.isin(oracle),'inclusion_frequency'].sum()/3}
  actual['exact3_percent']=100*budget.loc[budget.method.eq(method)&budget.cohort.eq('complete_vector_9')&budget.endpoint.eq('r_min')&budget.k.eq(3),'optimal_shortlist_probability'].item()
  for c,label in [('complete_vector_9','all9'),('Y_free_complete_6','Yfree6')]:
   for e,name in [('r_min','retention'),('N_eff_over_n','evenness')]:
    z=budget[budget.method.eq(method)&budget.cohort.eq(c)&budget.endpoint.eq(e)];actual[label+'_'+name]=z.loc[z.k<z.n,'expected_mean'].mean()
  for metric,value in actual.items():
   tolerance=.005 if metric.endswith('percent') else .00005;delta=abs(value-ref[metric]);rows.append(dict(manuscript_location='Table S33: '+ref.manuscript_method+' '+metric,reported_value=ref[metric],recomputed_value=value,absolute_difference=delta,tolerance=tolerance,verification_status='passed' if delta<=tolerance else 'failed'))
 d=pd.DataFrame(rows);d.to_csv(R/'docs/table_S33_verification.csv',index=False)
 if not d.verification_status.eq('passed').all():raise AssertionError(d[d.verification_status.ne('passed')].to_string(index=False))
 print('All',len(d),'published Table S33 values match at displayed precision. Archive methods retained separately.')
if __name__=='__main__':main()
