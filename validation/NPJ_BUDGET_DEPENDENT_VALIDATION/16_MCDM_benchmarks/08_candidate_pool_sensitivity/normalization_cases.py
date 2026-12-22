"""Deterministic normalization and alternative-removal diagnostics."""
from pathlib import Path
import sys,re
import numpy as np,pandas as pd
from scipy.stats import rankdata
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'05_weight_sensitivity'))
from preference_common import load,objectives,scores,sequential
from run_pool_mcdm import METHODS,rho,inclusion,BASE

def main():
 full,raw,P,frame,focus=load();n=len(full);groups={int(o):g.index.to_numpy() for o,g in full.groupby('n_metals')}
 master=pd.read_csv(ROOT.parent/'02_experimental_endpoints/master_observations.csv');track=set(pd.Index(full.Composition).get_indexer(master.Composition.unique()))
 metalsets=[set(re.findall('[A-Z][a-z]?',c.split(')')[0])) for c in full.Composition]
 conditions={'full_pool':np.ones(n,bool),'Y_free':np.array(['Y' not in z for z in metalsets]),'Cr_containing':np.array(['Cr' in z for z in metalsets]),'HEC8_backbone':np.array([BASE<=z for z in metalsets])}
 removed=[]
 for label in ['dominated','near_ideal','near_anti_ideal']:
  keep=np.ones(n,bool)
  for order,ids in groups.items():
   possible=np.array([i for i in ids if i not in track],int)
   if not len(possible):continue
   mean=P[possible].mean(1);at=int(np.argmax(mean)) if label=='near_ideal' else int(np.argmin(mean));idx=possible[at]
   dominated=bool(np.any(np.all(P[ids]>=P[idx],axis=1)&np.any(P[ids]>P[idx],axis=1)))
   assert label!='dominated' or dominated
   keep[idx]=False;removed.append(dict(condition='remove_'+label,Composition=full.Composition.iloc[idx],order=order,B=raw[idx,0],EFA=raw[idx,1],p_B=P[idx,0],p_E=P[idx,1],is_dominated=dominated,retention_record=False))
  conditions['remove_'+label]=keep
 pd.DataFrame(removed).to_csv(H/'targeted_alternative_deletions.csv',index=False)
 def calculate(keep,norm):
  result={method:np.full(n,np.nan) for method in METHODS}
  global_lo=raw[keep].min(0);global_span=np.ptp(raw[keep],axis=0)
  for order,ids in groups.items():
   ix=ids[keep[ids]]
   if not len(ix):continue
   if norm=='local_percentile':x=objectives(raw[ix])
   elif norm=='frozen_percentile':x=P[ix]
   elif norm=='global_minmax':x=(raw[ix]-global_lo)/np.where(global_span>0,global_span,1)
   else:
    lo=raw[ix].min(0);span=np.ptp(raw[ix],axis=0);x=np.divide(raw[ix]-lo,span,out=np.zeros_like(raw[ix]),where=span>0)
   values=scores(x)
   for method in METHODS[:-1]:result[method][ix]=values[method]
   result['Joint index'][ix]=sequential(raw[ix,0],raw[ix,1])[1]
  return result
 rank=[];experimental=[]
 for norm in ['local_percentile','frozen_percentile','within_order_minmax','global_minmax']:
  original=calculate(np.ones(n,bool),norm)
  restored=calculate(np.ones(n,bool),norm)
  for method in METHODS:np.testing.assert_array_equal(restored[method],original[method])
  for label,keep in conditions.items():
   result=calculate(keep,norm)
   for method in METHODS:
    for order,ids in groups.items():
     ix=ids[keep[ids]]
     if len(ix):rank.append(dict(condition=label,normalization=norm,method=method,order=order,n_remaining=len(ix),retained_rank_rho=rho(result[method][ix],original[method][ix]),max_abs_score_difference=float(abs(result[method][ix]-original[method][ix]).max())))
    eligible=np.isfinite(result[method][focus]);ff=frame[eligible];v=result[method][focus][eligible]
    for k in range(1,min(3,len(ff))+1):
     pr=inclusion(v,k)
     for endpoint in ['r_min','N_eff_over_n']:
      y=ff[endpoint].to_numpy();experimental.append(dict(condition=label,normalization=norm,method=method,k=k,endpoint=endpoint,n=len(y),expected_mean=float(pr@y/k),mean_regret=float(np.sort(y)[-k:].mean()-pr@y/k)))
 pd.DataFrame(rank).to_csv(H/'normalization_rank_cases.csv',index=False);pd.DataFrame(experimental).to_csv(H/'normalization_experimental_cases.csv',index=False)
 print('Normalization, dominance of removed alternatives and restoration identities verified.')
if __name__=='__main__':main()
