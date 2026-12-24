"""Independent checks of reported shortlist and exhaustive-pool summaries."""
from pathlib import Path
import json,math
import numpy as np,pandas as pd
from scipy.stats import rankdata
R=Path(__file__).resolve().parents[1]
def main():
 D=R/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION/08_uncertainty_and_robustness';m=pd.read_csv(R/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION/02_experimental_endpoints/master_observations.csv').set_index('record_id')
 z=np.load(D/'complete_vector_measured_scores.npz');methods=z['methods'].tolist();records=z['record_ids'].tolist()
 f=m.loc[records];ids=np.where(f.same_scope_complete_vector_available.astype(bool))[0];y=f.iloc[ids].r_min.to_numpy();s=z['scores'][:,methods.index('Joint index'),:][:,ids]
 lo=rankdata(-np.round(s,12),axis=1,method='min')-1;hi=rankdata(-np.round(s,12),axis=1,method='max');inclusion=np.clip((3-lo)/(hi-lo),0,1)
 oracle=np.zeros(len(y));oracle[np.argsort(-y)[:3]]=1
 precision=float(np.mean(inclusion@oracle/3));exact=[]
 for row in s:
  tau=np.sort(row)[-3];above=row>tau+1e-12;tie=abs(row-tau)<=1e-12;need=3-above.sum()
  possible=np.all(~above|oracle.astype(bool)) and np.all(~oracle.astype(bool)|above|tie)
  exact.append(1/math.comb(int(tie.sum()),int(need)) if possible else 0)
 output=[]
 def add(location,reported,value,tolerance):
  delta=abs(float(reported)-float(value));status='passed' if delta<=tolerance else 'failed'
  output.append(dict(manuscript_location=location,reported_value=reported,recomputed_value=value,absolute_difference=delta,tolerance=tolerance,verification_status=status))
 add('Shortlist Precision@3',72.62,100*precision,.005);add('Shortlist exact top-three recovery',28.32,100*np.mean(exact),.005)
 for cohort,n,reported in [('complete_vector_9',9,[.4966,.9673]),('Y_free_complete_6',6,[.5582,.9764])]:
  for endpoint,target in zip(['r_min','N_eff_over_n'],reported):
   with np.load(D/('complete_vector_expected_'+cohort+'_'+endpoint+'.npz')) as a:
    ix=a['methods'].tolist().index('Joint index');v=a['expected'][:,ix,:n-1].mean()
   add(cohort+' all nontrivial budgets '+endpoint,target,v,.00005)
 P=R/'validation/NPJ_COMPUTATIONAL_VALIDATION/02_candidate_pool_sensitivity';d=pd.read_csv(P/'exact_size_matched_rho_distribution.csv');j=json.loads((P/'exact_summary.json').read_text())
 add('Exact size-matched competitor pools',8617287,d.pool_frequency.sum(),0)
 add('Pools at or below restricted-family rho (%)',95.53,100*d.loc[d.rho<=j['restricted_backbone_rho']+1e-12,'pool_frequency'].sum()/d.pool_frequency.sum(),.005)
 out=R/'docs/numerical_verification.csv';pd.DataFrame(output).to_csv(out,index=False)
 if any(x['verification_status']!='passed' for x in output):raise AssertionError(pd.DataFrame(output).to_string(index=False))
 print(pd.DataFrame(output).to_string(index=False))
if __name__=='__main__':main()
