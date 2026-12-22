"""Reproduce seed-budget tables from the compact saved measured score arrays."""
import numpy as np,pandas as pd
from uncertainty_budgets import ROOT,OUT,METHODS,subset_mixture,subset_values,wquant
def main():
 master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
 defs={'complete_vector_9':master.same_scope_complete_vector_available.astype(bool),'Y_free_complete_6':master.same_scope_complete_vector_available.astype(bool)&master.Y_present.eq(0),'new_6':master.this_work.astype(bool),'evenness_11':master.N_eff_over_n.notna(),'Y_free_evenness_8':master.N_eff_over_n.notna()&master.Y_present.eq(0)}
 combined=[];paired=[]
 for arm in 'AB':
  with np.load(OUT/f'trained_{arm}_observed_scores.npz',allow_pickle=False) as saved:
   score=saved['scores'];seeds=saved['seeds'];np.testing.assert_array_equal(saved['methods'],METHODS);np.testing.assert_array_equal(saved['record_ids'],master.record_id.astype(str))
  for name,use in defs.items():
   frame=master[use];ids=frame.index.to_numpy();n=len(frame)
   for endpoint in (['N_eff_over_n'] if name in ['evenness_11','Y_free_evenness_8'] else ['r_min','N_eff_over_n']):
    y=frame[endpoint].to_numpy(float);bits,card,values=subset_values(y)
    mix,expected=subset_mixture(score[:,:,ids],bits,card,values[:,0])
    for m,method in enumerate(METHODS):
     for k in range(1,n+1):
      masks=bits[card==k];w=mix[m,masks];means=values[masks,0];oracle=np.sort(y)[-k:].mean();optimal=np.isclose(means,oracle,rtol=0,atol=1e-12)
      bestmask=sum(1<<i for i,v in enumerate(y) if np.isclose(v,y.max(),rtol=0,atol=1e-12))
      combined.append(dict(arm=arm,cohort=name,endpoint=endpoint,method=method,k=k,n=n,trained_seeds=len(seeds),expected_mean=float(w@means),expected_regret=float(w@(oracle-means)),optimal_shortlist_probability=float(w@optimal),zero_regret_probability=float(w@optimal),best_composition_probability=float(w@((masks&bestmask)!=0)),mean_performance_p05=wquant(means,w,.05),mean_performance_median=wquant(means,w,.5),mean_performance_p95=wquant(means,w,.95),uncertainty_source='independent_HEC5_training_seeds'))
      if m!=1:
       delta=expected[:,1,k-1]-expected[:,m,k-1]
       paired.append(dict(arm=arm,cohort=name,endpoint=endpoint,comparator=method,k=k,n=n,seeds=len(seeds),mean_delta=float(delta.mean()),minimum_delta=float(delta.min()),maximum_delta=float(delta.max()),positive_seeds=int((delta>1e-12).sum()),equal_seeds=int((abs(delta)<=1e-12).sum()),negative_seeds=int((delta<-1e-12).sum())))
 pd.DataFrame(combined).to_csv(OUT/'trained_seed_budget_performance.csv',index=False)
 pd.DataFrame(paired).to_csv(OUT/'trained_seed_paired_differences.csv',index=False)
 print('Reproduced trained-seed budget tables from compact measured scores.')
if __name__=='__main__':main()
