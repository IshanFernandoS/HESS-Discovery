"""101 objective weights and fully enumerated threshold-design sensitivities."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
from preference_common import *
METHODS=['WSM','WPM','TOPSIS_fixed','TOPSIS_vector','VIKOR','Chebyshev','Epsilon_B']
def main():
 start=time.monotonic();full,raw,P,frame,focus=load();n=len(full);rows=[];vikor=[];ranking=[];cube=np.zeros((len(METHODS),101,n),np.float64)
 for iw,w in enumerate(np.linspace(0,1,101)):
  vals={key:np.zeros(n) for key in METHODS}
  for order,g in full.groupby('n_metals'):
   result=scores(P[g.index],float(w))
   for key in METHODS:vals[key][g.index]=result[key]
  for j,key in enumerate(METHODS):
   cube[j,iw]=vals[key]
   for row in outcome_table(vals[key][focus],frame):rows.append(dict(method=key,weight_basin=round(float(w),2),**row))
  if iw%20==0:print('weight',iw,flush=True)
 for v in np.linspace(0,1,11):
  value=np.zeros(n)
  for order,g in full.groupby('n_metals'):value[g.index]=scores(P[g.index],.5,float(v))['VIKOR']
  for row in outcome_table(value[focus],frame):vikor.append(dict(method='VIKOR',weight_basin=.5,v=round(float(v),1),**row))
 # Candidate-wise rank and selection acceptability under the finite uniform weight grid.
 for j,key in enumerate(METHODS):
  expected=np.zeros(n);spread=np.zeros(n);worst=np.zeros(n);best=np.zeros(n);top={f:np.zeros(n) for f in [.05,.10,.20]}
  for order,g in full.groupby('n_metals'):
   value=cube[j][:,g.index]
   lower=rankdata(-value,axis=1,method='min');upper=rankdata(-value,axis=1,method='max');r=(lower+upper)/2
   expected[g.index]=r.mean(0);spread[g.index]=r.std(0);best[g.index]=r.min(0);worst[g.index]=r.max(0)
   for f in top:
    k=int(np.ceil(f*len(g)));top[f][g.index]=np.clip((k-lower+1)/(upper-lower+1),0,1).mean(0)
  for i,rr in full.iterrows():ranking.append(dict(method=key,Composition=rr.Composition,n_metals=rr.n_metals,expected_rank=expected[i],rank_sd=spread[i],best_rank=best[i],worst_rank=worst[i],fraction_weights_top5=top[.05][i],fraction_weights_top10=top[.10][i],fraction_weights_top20=top[.20][i]))
 np.savez_compressed(H/'weight_grid_scores.npz',scores=cube,methods=np.array(METHODS),weights=np.linspace(0,1,101),compositions=full.Composition.to_numpy(dtype=str))
 pd.DataFrame(rows).to_csv(H/'weight_budget_performance.csv',index=False);pd.DataFrame(vikor).to_csv(H/'VIKOR_v_sensitivity.csv',index=False);pd.DataFrame(ranking).to_csv(H/'weight_grid_rank_acceptability.csv',index=False)
 # Give the joint method its own corresponding design sensitivity.
 threshold=[];arrays=[];configs=[]
 ranges=[(.05,.30),(.05,.50),(.10,.50)]
 for ar in ranges:
  for er in ranges:
   for profile in ['uniform','alpha_increasing','alpha_decreasing','eta_increasing','eta_decreasing']:
    for reversed_order in [False,True]:
     for conditional in [True,False]:
      value=np.zeros(n);f0=None
      for order,g in full.groupby('n_metals'):
       a,b=raw[g.index,0],raw[g.index,1]
       if reversed_order:a,b=b,a
       _,value[g.index],f0=sequential(a,b,*ar,*er,profile,conditional)
      config=dict(alpha_low=ar[0],alpha_high=ar[1],eta_low=er[0],eta_high=er[1],profile=profile,reversed=reversed_order,conditional=conditional,f0=f0,first_objective='EFA' if reversed_order else 'Basin',second_objective='Basin' if reversed_order else 'EFA')
      if ar==(.05,.50) and er==(.05,.50) and profile=='uniform' and not reversed_order and conditional:
       np.testing.assert_allclose(value,full['Joint index'],rtol=0,atol=1e-12)
      case=len(configs);configs.append(dict(config=case,**config));arrays.append(value)
      for row in outcome_table(value[focus],frame):threshold.append(dict(config=case,**config,**row))
 pd.DataFrame(threshold).to_csv(H/'threshold_preference_budget_performance.csv',index=False)
 pd.DataFrame(configs).to_csv(H/'threshold_preference_configurations.csv',index=False)
 np.savez_compressed(H/'threshold_preference_scores.npz',scores=np.array(arrays,np.float64),compositions=full.Composition.to_numpy(dtype=str))
 # Summarize average and worst expected regrets across every predefined preference.
 perf=pd.DataFrame(rows);summ=[]
 for (method,k,endpoint),g in perf.groupby(['method','k','endpoint']):summ.append(dict(method=method,k=k,endpoint=endpoint,n_preferences=len(g),mean_regret=g.expected_regret.mean(),worst_expected_regret=g.expected_regret.max(),best_expected_regret=g.expected_regret.min(),median_expected_regret=g.expected_regret.median()))
 for (k,endpoint),g in pd.DataFrame(threshold).groupby(['k','endpoint']):summ.append(dict(method='Joint design sensitivity',k=k,endpoint=endpoint,n_preferences=len(g),mean_regret=g.expected_regret.mean(),worst_expected_regret=g.expected_regret.max(),best_expected_regret=g.expected_regret.min(),median_expected_regret=g.expected_regret.median()))
 pd.DataFrame(summ).to_csv(H/'preference_grid_regret_summary.csv',index=False)
 (H/'run_manifest.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,weights=101,threshold_profiles=len(configs),cohort=len(frame),methods=METHODS,precision='Preference calculations and compressed score cubes use float64 throughout.',epsilon_definition='Basin-percentile eligibility threshold epsilon=w, followed by EFA; if the budget exceeds eligible candidates, remaining candidates are ranked by EFA. This is a specified finite-budget epsilon-ranking variant.'),indent=2))
 print('Weight/threshold sensitivity complete',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
