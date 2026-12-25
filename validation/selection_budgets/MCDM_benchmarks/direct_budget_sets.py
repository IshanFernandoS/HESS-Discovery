"""Exact direct-set MCDM performance on measured cohorts with common constraints."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];M=R/'16_MCDM_benchmarks'
sys.path.insert(0,str(R));sys.path.insert(0,str(M/'01_method_implementation'))
from budget_engine import feasible,choose,oracle_weights
from mcdm import choose_set,hypervolume,hypervolume_contributions
def constrained_hv(x,z,k,method,reference):
 n=len(x);states={():1.} if method=='HV greedy' else {tuple(range(n)):1.}
 for step in range(k if method=='HV greedy' else n-k):
  nxt={}
  for cur,p in states.items():
   options=[j for j in range(n) if j not in cur] if method=='HV greedy' else list(cur)
   valid=[];value=[]
   for j in options:
    child=tuple(sorted((*cur,j))) if method=='HV greedy' else tuple(i for i in cur if i!=j)
    # A partial state must contain, or be contained in, a permitted final subset.
    if method=='HV greedy':possible=np.any(z[:,child].sum(1)==len(child))
    else:possible=np.any(z[:,[i for i in range(n) if i not in child]].sum(1)==0)
    if not possible:continue
    valid.append(child)
    value.append(hypervolume(x[list(child)],reference) if method=='HV greedy' else hypervolume(x[list(child)],reference))
   # Greedy addition maximizes volume, contribution removal retains the greatest volume.
   if not valid:raise ValueError('No feasible completion')
   value=np.array(value);best=np.isclose(value,value.max(),rtol=0,atol=1e-12)
   for child in np.array(valid,dtype=object)[best]:
    key=tuple(child);nxt[key]=nxt.get(key,0)+p/int(best.sum())
  states=nxt
 masks=np.zeros((len(states),n),int);pr=[]
 for i,(c,p) in enumerate(states.items()):masks[i,list(c)]=1;pr.append(p)
 assert np.isclose(sum(pr),1)
 return masks,np.array(pr)
def main():
 obs=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv')
 cohorts=json.loads((R/'02_experimental_endpoints/cohorts.json').read_text())
 score=pd.read_csv(R/'01_screening_methods/candidate_scores.csv').set_index('Composition')
 rows=[];members=[];statuses=[]
 for cohort,ids in cohorts.items():
  frame=obs[obs.record_id.isin(ids)].copy()
  if cohort.startswith('I_'):
   num=frame.select_dtypes(include=[np.number]).columns;txt=[c for c in frame.columns if c not in num and c!='Composition']
   frame=frame.groupby('Composition')[txt].first().join(frame.groupby('Composition')[list(num)].mean()).reset_index()
  for endpoint,column in [('retention','r_min'),('evenness','N_eff_over_n')]:
   f=frame[frame[column].notna()].reset_index(drop=True);N=len(f)
   x=score.loc[f.Composition,['Basin percentile','EFA percentile']].to_numpy()
   y=f[column].to_numpy()
   for scenario in ['unrestricted','order_balanced']:
    for k in range(1,N+1):
     z=feasible(f,k,scenario);opt,w=oracle_weights(z,y);best=float((opt@y).mean()/k)
     for method,reference,eps in [('HV greedy',(0,0),None),('HV environmental',(0,0),None),('HV greedy',(-.1,-.1),None),('HV greedy',(0,.1),None)]+[(m,(0,0),e) for m in ['Epsilon EFA','Epsilon basin'] for e in [.5,.6,.7,.8,.9,.95]]:
      label=method+(f' ref={reference}' if method.startswith('HV') else f' floor={eps}')
      if method.startswith('Epsilon'):
       eligible=x[:,0 if method=='Epsilon EFA' else 1]>=eps;allowed=z[z[:,~eligible].sum(1)==0]
       if len(allowed):
        chosen=choose(allowed,x[:,1 if method=='Epsilon EFA' else 0]);probs=np.full(len(chosen),1/len(chosen))
       else:
        statuses.append(dict(cohort=cohort,endpoint=endpoint,scenario=scenario,k=k,method=label,feasible=False));continue
      elif scenario=='unrestricted':
       result=choose_set(x,k,method=method,reference=reference)
       chosen=np.zeros((len(result['sets']),N),int)
       for i,indices in enumerate(result['sets']):chosen[i,list(indices)]=1
       probs=np.array(result['probabilities'])
      else:chosen,probs=constrained_hv(x,z,k,method,reference)
      means=chosen@y/k;vals=np.stack([y[a.astype(bool)] for a in chosen])
      row=dict(cohort=cohort,endpoint=endpoint,scenario=scenario,N=N,k=k,method=label,mean=float(probs@means),median=float(probs@np.median(vals,axis=1)),worst=float(probs@vals.min(1)),best=float(probs@vals.max(1)),regret=best-float(probs@means),recovery=float(probs@(chosen@w/k)),zero_regret_probability=float(probs@np.isclose(means,best,rtol=0,atol=1e-12)),tie_states=len(chosen),feasible=True)
      rows.append(row)
      allocation=probs@chosen
      for i in np.flatnonzero(allocation):members.append(dict(cohort=cohort,endpoint=endpoint,scenario=scenario,k=k,method=label,record_id=f.record_id.iloc[i],membership=allocation[i]))
      statuses.append(dict(cohort=cohort,endpoint=endpoint,scenario=scenario,k=k,method=label,feasible=True))
   print('direct',cohort,endpoint,flush=True)
 pd.DataFrame(rows).to_csv(M/'04_budget_performance/direct_set_budget_metrics.csv',index=False)
 pd.DataFrame(members).to_csv(M/'04_budget_performance/direct_set_memberships.csv.gz',index=False)
 pd.DataFrame(statuses).to_csv(M/'04_budget_performance/direct_set_feasibility.csv',index=False)
if __name__=='__main__':main()
