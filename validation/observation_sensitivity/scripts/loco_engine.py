"""Analytic uniform-boundary shortlist expectations; no score recalculation."""
from pathlib import Path
from math import comb
import numpy as np

METRICS=['precision','exact_recovery','selected_mean','regret']
ENDPOINTS=['r_min','N_eff_over_n']
COMB=np.zeros((12,12),dtype=np.float64)
for n in range(12):
 for k in range(n+1):COMB[n,k]=comb(n,k)

def oracle(y,k):
 y=np.asarray(y,float);tau=np.sort(y)[-k]
 required=y>tau;allowed=y>=tau;tied=y==tau
 weights=required.astype(float)+tied*(k-required.sum())/tied.sum()
 return required,allowed,weights

def evaluate(scores,outcomes,rank_outcomes=None):
 """Return [draw,method,k,endpoint,metric], expected inclusion and oracle data.

 Scores are archived favourable priorities. Exact equality determines their ties.
 Artificial outcome-rank ties affect overlap/exact recovery only, never means.
 """
 s=np.asarray(scores,float);y=np.asarray(outcomes,float)
 assert s.ndim==3 and y.shape==(s.shape[-1],2) and np.isfinite(s).all() and np.isfinite(y).all()
 d,m,n=s.shape;ry=y if rank_outcomes is None else np.asarray(rank_outcomes,float)
 result=np.empty((d,m,n-1,2,4));inclusions=np.empty((m,n-1,n));oracles=[]
 sorted_scores=np.sort(s,axis=2)
 max_mass_error=0.
 for k in range(1,n):
  threshold=sorted_scores[:,:,-k,None]
  above=s>threshold;tie=s==threshold
  a=above.sum(2);t=tie.sum(2);need=k-a
  inclusion=above+tie*(need/t)[:,:,None]
  max_mass_error=max(max_mass_error,float(abs(inclusion.sum(2)-k).max()))
  assert max_mass_error<2e-12
  inclusions[:,k-1]=inclusion.mean(0)
  denominator=COMB[t,need]
  for e in range(2):
   req,allow,w=oracle(ry[:,e],k)
   mean=np.einsum('dmn,n->dm',inclusion,y[:,e])/k
   precision=np.einsum('dmn,n->dm',inclusion,w)/k
   missing=(~above&req[None,None,:]).sum(2)
   missing_outside_tie=(~above&~tie&req[None,None,:]).any(2)
   mandatory_bad=(above&~allow[None,None,:]).any(2)
   optional_allowed=(tie&allow[None,None,:]).sum(2)-missing
   remaining=need-missing
   valid=(~missing_outside_tie)&(~mandatory_bad)&(remaining>=0)&(optional_allowed>=remaining)
   exact=np.zeros((d,m));exact[valid]=COMB[optional_allowed[valid],remaining[valid]]/denominator[valid]
   ideal=np.sort(y[:,e])[-k:].mean()
   result[:,:,k-1,e,0]=precision
   result[:,:,k-1,e,1]=exact
   result[:,:,k-1,e,2]=mean
   result[:,:,k-1,e,3]=ideal-mean
   oracles.append(dict(k=k,endpoint=ENDPOINTS[e],required=req,allowed=allow,weights=w,numerical_oracle_mean=float(ideal),ordinal_oracle_expected_mean=float(w@y[:,e]/k)))
 assert np.isfinite(result).all()
 assert result[:,:,:,:,0:2].min()>=-1e-12 and result[:,:,:,:,0:2].max()<=1+1e-12
 assert result[:,:,:,:,3].min()>=-1e-12
 return result,inclusions,oracles,max_mass_error

def distribution(a,axis=0):
 a=np.asarray(a,float)
 return dict(mean=np.mean(a,axis=axis),median=np.median(a,axis=axis),p05=np.quantile(a,.05,axis=axis),p95=np.quantile(a,.95,axis=axis),positive=np.mean(a>1e-12,axis=axis),tied=np.mean(abs(a)<=1e-12,axis=axis),negative=np.mean(a< -1e-12,axis=axis))

def rank_with_tolerance(values,higher=True,tol=1e-12):
 v=np.asarray(values,float);order=np.argsort(-v if higher else v,kind='stable');ranks=np.empty(len(v));start=0
 while start<len(order):
  end=start+1
  while end<len(order) and abs(v[order[end]]-v[order[start]])<=tol:end+=1
  ranks[order[start:end]]=(start+1+end)/2;start=end
 return ranks
