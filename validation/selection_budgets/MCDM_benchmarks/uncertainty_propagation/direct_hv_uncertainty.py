"""Exact direct-HV selector tie paths on measured eligible cohorts under all EFA draws."""
from pathlib import Path
import sys,time
import numpy as np,pandas as pd
from numba import njit
from analyse_mcdm_uncertainty import BASE,ROOT,OUT,cvar,hv_values
sys.path.insert(0,str(ROOT/'08_uncertainty_and_robustness'))
from uncertainty_budgets import subset_values,wquant

@njit(cache=True)
def hv_masks(x):
 n=len(x);order=np.argsort(x[:,0])[::-1];out=np.zeros(1<<n)
 for mask in range(1,1<<n):
  ymax=0.;value=0.
  for i in order:
   if mask&(1<<i) and x[i,1]>ymax:
    value+=x[i,0]*(x[i,1]-ymax);ymax=x[i,1]
  out[mask]=value
 return out

@njit(cache=True)
def direct_mixture(criteria,card,endpoint):
 nd,n,_=criteria.shape;total=1<<n
 mix=np.zeros((2,total));expected=np.zeros((nd,2,n))
 for d in range(nd):
  hv=hv_masks(criteria[d])
  for method in range(2):
   prob=np.zeros(total)
   prob[0 if method==0 else total-1]=1
   for step in range(n):
    k=step if method==0 else n-step
    nextp=np.zeros(total)
    for mask in range(total):
     if card[mask]!=k or prob[mask]==0:continue
     best=-1e100;choices=np.zeros(n,np.int64);gains=np.zeros(n);nc=0
     for j in range(n):
      active=bool(mask&(1<<j))
      if active==(method==1):
       target=mask^(1<<j)
       gain=(hv[target]-hv[mask])
       choices[nc]=target;gains[nc]=gain;nc+=1
       if gain>best:best=gain
     tied=0
     for j in range(nc):
      if abs(gains[j]-best)<=1e-12:tied+=1
     for j in range(nc):
      if abs(gains[j]-best)<=1e-12:nextp[choices[j]]+=prob[mask]/tied
    prob=nextp;k=step+1 if method==0 else n-step-1
    if k>0:
     for mask in range(total):
      mix[method,mask]+=prob[mask]/nd
      expected[d,method,k-1]+=prob[mask]*endpoint[mask]
   if method==1:
    mix[method,total-1]+=1/nd
    expected[d,method,n-1]=endpoint[total-1]
 return mix,expected

def main():
 t=time.perf_counter();master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
 with np.load(OUT/'criterion_draws.npz',allow_pickle=False) as z:
  np.testing.assert_array_equal(z['record_ids'],master.record_id.astype(str));criteria=z['values']
 defs={'complete_vector_9':master.same_scope_complete_vector_available.astype(bool),'Y_free_complete_6':master.same_scope_complete_vector_available.astype(bool)&master.Y_present.eq(0),'new_6':master.this_work.astype(bool),'evenness_11':master.N_eff_over_n.notna()}
 rows=[];members=[];hvrows=[]
 for name,use in defs.items():
  frame=master[use];ids=frame.index.to_numpy();n=len(frame);card=np.array([int(i).bit_count() for i in range(1<<n)])
  for endpoint in (['N_eff_over_n'] if name=='evenness_11' else ['r_min','N_eff_over_n']):
   y=frame[endpoint].to_numpy(float);bits,_,val=subset_values(y)
   mix,expected=direct_mixture(criteria[:,ids],card,val[:,0])
   np.savez_compressed(OUT/f'direct_HV_{name}_{endpoint}.npz',mixture=mix,expected=expected,methods=np.array(['HV greedy','HV environmental']),record_ids=frame.record_id.to_numpy(str))
   for j,method in enumerate(['HV greedy','HV environmental']):
    for k in range(1,n+1):
     allowed=bits[card[bits]==k];w=mix[j,allowed];np.testing.assert_allclose(w.sum(),1,atol=1e-10)
     means=val[allowed,0];oracle=np.sort(y)[-k:].mean();regret=np.maximum(oracle-means,0)
     entry=dict(source='EFA_only_equal_weights',cohort=name,endpoint=endpoint,method=method,k=k,n=n,draws=len(criteria),expected_mean=float(w@means),median_mean=wquant(means,w,.5),performance_p05=wquant(means,w,.05),performance_p95=wquant(means,w,.95),expected_regret=float(w@regret),regret_median=wquant(regret,w,.5),regret_p95=wquant(regret,w,.95),worst_observed_regret=float(regret[w>1e-14].max()),CVaR90=cvar(regret,w,.9),CVaR95=cvar(regret,w,.95),optimal_shortlist_probability=float(w@np.isclose(means,oracle,atol=1e-12,rtol=0)),expected_worst_retained=float(w@val[allowed,1]))
     if endpoint=='r_min':
      for floor in [.10,.25,.50]:entry['probability_all_retention_ge_'+str(floor)]=float(w@(val[allowed,1]>=floor))
     rows.append(entry)
     for i,rid in enumerate(frame.record_id):members.append(dict(source='EFA_only_equal_weights',cohort=name,endpoint=endpoint,method=method,k=k,record_id=rid,inclusion_frequency=float(w@((allowed&(1<<i))!=0))))
     if endpoint=='r_min':
      hv=hv_values(frame.r_min.to_numpy(),frame.N_eff_over_n.to_numpy())[allowed];oraclehv=hv.max();rhv=oraclehv-hv
      hvrows.append(dict(source='EFA_only_equal_weights',cohort=name,method=method,k=k,n=n,expected_experimental_HV=float(w@hv),oracle_HV=oraclehv,expected_HV_regret=float(w@rhv),HV_CVaR90=cvar(rhv,w,.9),HV_CVaR95=cvar(rhv,w,.95),HV_optimal_probability=float(w@np.isclose(hv,oraclehv,atol=1e-12,rtol=0)),reference_retention=0,reference_evenness=0))
   print('Direct HV',name,endpoint,round(time.perf_counter()-t,1),flush=True)
 pd.DataFrame(rows).to_csv(OUT/'direct_HV_budget_performance.csv',index=False)
 pd.DataFrame(members).to_csv(OUT/'direct_HV_inclusion.csv',index=False)
 pd.DataFrame(hvrows).to_csv(OUT/'direct_HV_experimental_hypervolume.csv',index=False)
 print('Completed direct HV seconds',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
