"""Exact experimental shortlist enumeration with score and oracle ties."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.stats import rankdata
@lru_cache(None)
def masks(n,k):
 result=np.zeros((__import__('math').comb(n,k),n),dtype=np.int8)
 for j,c in enumerate(combinations(range(n),k)):result[j,list(c)]=1
 return result
def feasible(frame,k,scenario):
 z=masks(len(frame),k)
 if scenario=='unrestricted':return z
 if scenario=='unique_chemistry':
  groups=frame.Composition.astype(str).to_numpy()
  levels=np.unique(groups)
  keep=np.ones(len(z),bool)
  for g in levels:keep &= z[:,groups==g].sum(1)<=1
  return z[keep]
 key='n_metals' if scenario=='order_balanced' else 'dependency_group'
 groups=frame[key].astype(str).to_numpy();levels=np.unique(groups)
 counts=np.stack([z[:,groups==g].sum(1) for g in levels],axis=1)
 cap=np.array([np.sum(groups==g) for g in levels]);keep=np.ones(len(z),bool)
 for a in range(len(levels)):
  for b in range(len(levels)):
   keep &= (counts[:,a]<=counts[:,b]+1)|(counts[:,b]==cap[b])
 return z[keep]
def choose(feasible_masks,score):
 score=np.asarray(score,float);assert np.isfinite(score).all()
 # Lexicographic level counts preserve ranking under every monotonic transform.
 rank=rankdata(-score,method='dense').astype(int)-1
 levels=rank.max()+1;base=len(score)+1
 code=base**(levels-1-rank).astype(np.int64)
 val=feasible_masks.astype(np.int64)@code
 return feasible_masks[val==val.max()]
def stats(z,y):
 k=int(z[0].sum());v=np.asarray(y,float);observed=np.stack([v[m.astype(bool)] for m in z])
 return dict(mean=float(observed.mean()),median=float(np.median(observed,axis=1).mean()),worst=float(observed.min(1).mean()),best=float(observed.max(1).mean()),sd=float(observed.std(1,ddof=0).mean()),range=float(np.ptp(observed,axis=1).mean()))
def oracle_weights(z,y):
 sums=z@np.asarray(y)
 opt=z[np.isclose(sums,sums.max(),rtol=0,atol=1e-12)]
 return opt,opt.mean(0)
def ndcg(score,y,k):
 score=np.asarray(score,float);v=np.asarray(y,float)
 discount=1/np.log2(np.arange(1,len(v)+1)+1)
 order=np.argsort(-score,kind='stable');s=score[order];values=v[order]
 dcg=0.;start=0
 while start<len(v):
  end=start+1
  while end<len(v) and s[end]==s[start]:end+=1
  dcg+=values[start:end].mean()*discount[start:min(end,k)].sum()
  start=end
 idcg=(np.sort(v)[::-1][:k]*discount[:k]).sum()
 return dcg/idcg if idcg else np.nan
