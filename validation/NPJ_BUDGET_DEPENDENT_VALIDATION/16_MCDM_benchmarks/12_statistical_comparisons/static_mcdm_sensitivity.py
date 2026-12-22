"""Paired MCDM comparisons with chemistry/source omission and Y-ordinal sensitivity."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parent
sys.path.insert(0,str(ROOT));from budget_engine import choose,masks
def main():
 master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
 with np.load(BASE/'06_uncertainty_propagation/EFA_only_equal_weights_measured_scores.npz',allow_pickle=False) as z:
  names=z['methods'].tolist();det=z['deterministic']
 joint=names.index('Joint index')
 defs={'complete_vector_9':master.same_scope_complete_vector_available.astype(bool),'Y_free_complete_6':master.same_scope_complete_vector_available.astype(bool)&master.Y_present.eq(0),'new_6':master.this_work.astype(bool),'evenness_11':master.N_eff_over_n.notna()}
 rows=[];ordinals=[]
 for cohort,use in defs.items():
  g=master[use]
  cases=[('original','all',g)]
  for chem in g.Composition.unique():cases.append(('leave_chemistry_out',chem,g[~g.Composition.eq(chem)]))
  for src in g.dependency_group.unique():cases.append(('leave_source_out',src,g[~g.dependency_group.eq(src)]))
  for analysis,label,h in cases:
   if len(h)<2:continue
   ids=h.index.to_numpy();n=len(h)
   for endpoint in (['N_eff_over_n'] if cohort=='evenness_11' else ['r_min','N_eff_over_n']):
    y=h[endpoint].to_numpy();yt=y.copy()
    if endpoint=='r_min':
     useY=h.this_work.astype(bool).to_numpy()&h.Y_present.eq(1).to_numpy()
     if useY.any():yt[useY]=yt[useY].mean()
    for k in range(1,n+1):
     z=masks(n,k);oracle=(z@y/k).max();jointchoice=choose(z,det[joint,ids]);jw=jointchoice.mean(0);jmu=jw@y/k
     for j,method in enumerate(names):
      sel=choose(z,det[j,ids]);w=sel.mean(0);mu=w@y/k
      rows.append(dict(cohort=cohort,endpoint=endpoint,sensitivity=analysis,omitted=label,n=n,source_groups=h.dependency_group.nunique(),method=method,k=k,selected_mean=mu,selected_regret=oracle-mu,optimal_probability=float(np.mean(np.isclose(sel@y/k,oracle,atol=1e-12,rtol=0))),joint_minus_method_mean=jmu-mu,relative_joint_mean_difference=jmu/mu-1 if mu else np.nan,minimum_exchange_mass=float(abs(jw-w).sum()/2)))
      if analysis=='original' and endpoint=='r_min':ordinals.append(dict(cohort=cohort,method=method,k=k,n=n,numeric_mean_unchanged=mu,original_optimal_probability=float(np.mean(np.isclose(sel@y,(z@y).max(),rtol=0,atol=1e-12))),Y_tied_ordinal_optimal_probability=float(np.mean(np.isclose(sel@yt,(z@yt).max(),rtol=0,atol=1e-12)))))
 d=pd.DataFrame(rows);d.to_csv(BASE/'12_statistical_comparisons/static_omission_differences.csv',index=False)
 pd.DataFrame(ordinals).to_csv(BASE/'12_statistical_comparisons/Y_ordinal_recovery_sensitivity.csv',index=False)
 summary=[]
 for key,g in d.groupby(['cohort','endpoint','sensitivity','method','k']):
  summary.append(dict(zip(['cohort','endpoint','sensitivity','method','k'],key),comparisons=len(g),minimum_joint_mean_difference=g.joint_minus_method_mean.min(),maximum_joint_mean_difference=g.joint_minus_method_mean.max(),positive_joint=int((g.joint_minus_method_mean>1e-12).sum()),equal=int((abs(g.joint_minus_method_mean)<=1e-12).sum()),negative_joint=int((g.joint_minus_method_mean<-1e-12).sum())))
 pd.DataFrame(summary).to_csv(BASE/'12_statistical_comparisons/static_omission_summary.csv',index=False)
 print('Static MCDM paired omission sensitivities complete.')
if __name__=='__main__':main()
