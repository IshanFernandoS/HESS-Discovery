"""Two-benefit MCDM scores and direct budget-dependent set selectors.

All scalar outputs are oriented so that larger values are preferable.
The primary x input is the full within-order favourable percentile pair.
"""
from itertools import combinations
import math
import numpy as np
from scipy.stats import rankdata

def _x(x):
 x=np.asarray(x,dtype=float)
 if x.ndim!=2 or x.shape[1]!=2 or len(x)==0 or not np.isfinite(x).all():raise ValueError('x must be a finite N by 2 matrix')
 if x.min()<-1e-12 or x.max()>1+1e-12:raise ValueError('Benefit objectives must lie in [0,1]')
 return np.clip(x,0,1)

def _weights(w):
 if np.ndim(w)==0:w=np.array([float(w),1-float(w)])
 else:w=np.asarray(w,dtype=float)
 if w.shape!=(2,) or (w<0).any() or w.sum()<=0:raise ValueError('Two nonnegative weights required')
 return w/w.sum()

def _divide(a,b,fill=0.):
 return np.divide(a,b,out=np.full_like(np.asarray(a,dtype=float),fill),where=np.asarray(b)!=0)

def topsis(x,w=.5,fixed=False):
 x=_x(x);w=_weights(w)
 if fixed:
  y=x*w;ideal=w;anti=np.zeros(2)
 else:
  y=_divide(x,np.linalg.norm(x,axis=0))*w;ideal=y.max(0);anti=y.min(0)
 plus=np.linalg.norm(y-ideal,axis=1);minus=np.linalg.norm(y-anti,axis=1)
 return _divide(minus,minus+plus,fill=.5)

def vikor_components(x,w=.5,v=.5):
 x=_x(x);w=_weights(w)
 if not 0<=v<=1:raise ValueError('v must lie in [0,1]')
 regret=_divide(x.max(0)-x,np.ptp(x,axis=0))
 utility=(regret*w).sum(1);maximum=(regret*w).max(1)
 Q=v*_divide(utility-utility.min(),np.ptp(utility))+(1-v)*_divide(maximum-maximum.min(),np.ptp(maximum))
 return dict(S=utility,R=maximum,Q=Q)

def vikor_acceptance(x,w=.5,v=.5):
 z=vikor_components(x,w,v);order=np.argsort(z['Q'],kind='stable');n=len(order)
 if n==1:return dict(indices=order,advantage=True,stability=True)
 first=order[0];advantage=bool(z['Q'][order[1]]-z['Q'][first]>=1/(n-1))
 stability=bool(np.isclose(z['S'][first],z['S'].min()) or np.isclose(z['R'][first],z['R'].min()))
 if advantage and stability:chosen=np.flatnonzero(np.isclose(z['Q'],z['Q'][first],rtol=0,atol=1e-12))
 elif not advantage:chosen=np.flatnonzero(z['Q']-z['Q'][first]<1/(n-1))
 else:chosen=order[:2]
 return dict(indices=np.asarray(chosen,int),advantage=advantage,stability=stability)

def generalized_mean(x,r,w=.5):
 x=_x(x);w=_weights(w);active=w>0
 if r==0:return np.prod(np.power(x[:,active],w[active]),axis=1)
 if r==np.inf:return x[:,active].max(1)
 if r==-np.inf:return x[:,active].min(1)
 if r<0:
  result=np.zeros(len(x));good=(x[:,active]>0).all(1)
  result[good]=(np.sum(w[active]*x[good][:,active]**r,axis=1))**(1/r)
  return result
 return np.sum(w*x**r,axis=1)**(1/r)

def _pareto_sweep(x):
 """Exact 2D depth and strict dominator counts, O(N log N)."""
 n=len(x);order=np.lexsort((-x[:,1],-x[:,0]));levels=np.unique(x[:,1])[::-1]
 coord=np.searchsorted(-levels,-x[:,1])+1
 bit_count=np.zeros(len(levels)+1,int);bit_max=np.zeros(len(levels)+1,int)
 depth=np.empty(n,int);count=np.empty(n,int);start=0
 while start<n:
  end=start+1
  while end<n and np.array_equal(x[order[end]],x[order[start]]):end+=1
  ids=order[start:end];c=int(coord[ids[0]]);j=c;nn=0;mx=0
  while j>0:nn+=bit_count[j];mx=max(mx,bit_max[j]);j-=j&-j
  depth[ids]=mx+1;count[ids]=nn;j=c
  while j<len(bit_count):bit_count[j]+=len(ids);bit_max[j]=max(bit_max[j],mx+1);j+=j&-j
  start=end
 return depth,count

def pareto(x):
 x=_x(x);depth,count=_pareto_sweep(x);_,dominated=_pareto_sweep(-x)
 crowd=np.zeros(len(x))
 for level in np.unique(depth):
  ids=np.flatnonzero(depth==level);unique,inverse=np.unique(x[ids],axis=0,return_inverse=True);c=np.zeros(len(unique))
  if len(unique)<=2:c[:]=np.inf
  else:
   for j in range(2):
    order=np.argsort(unique[:,j],kind='stable');span=np.ptp(unique[:,j])
    if span==0:continue
    c[order[[0,-1]]]=np.inf
    c[order[1:-1]]+=(unique[order[2:],j]-unique[order[:-2],j])/span
  crowd[ids]=c[inverse]
 return dict(front=depth,depth=depth,dominator_count=count,dominated_count=dominated,crowding=crowd,ideal_distance=np.linalg.norm(1-x,axis=1))

def lexicographic(x,first=0,indifference=None):
 x=_x(x);primary=x[:,first].copy();secondary=x[:,1-first]
 if indifference is not None:primary=np.floor(primary/float(indifference))
 # Rank unique lexicographic keys so exact duplicates retain identical scores.
 keys=np.c_[primary,secondary];unique,inverse=np.unique(keys,axis=0,return_inverse=True)
 sorted_ids=np.lexsort((-unique[:,1],-unique[:,0]));rank=np.empty(len(unique))
 sizes=np.bincount(inverse,minlength=len(unique));done=0
 for i in sorted_ids:rank[i]=done+(sizes[i]+1)/2;done+=sizes[i]
 return 1-(rank[inverse]-.5)/len(x)

def scores(x,w=.5,v=.5,include_pareto=True):
 x=_x(x);ww=_weights(w);gap=(1-x)*ww
 result={'WSM':x@ww,'WPM':generalized_mean(x,0,ww),'TOPSIS vector':topsis(x,ww),'TOPSIS fixed':topsis(x,ww,True),'VIKOR':-vikor_components(x,ww,v)['Q'],'Chebyshev':-gap.max(1),'Augmented Chebyshev':-(gap.max(1)+1e-4*gap.sum(1))}
 for p in [1,2,3,5,10]:result[f'Compromise L{p}']=-np.sum(gap**p,axis=1)**(1/p)
 result['Compromise Linf']=-gap.max(1)
 result['Harmonic']=generalized_mean(x,-1,ww)
 for r in [-5,-2,-1,0,1,2,5]:result[f'Generalized mean r={r}']=generalized_mean(x,r,ww)
 result['Generalized minimum']=x[:,ww>0].min(1);result['Generalized maximum']=x[:,ww>0].max(1)
 result['Rank product']=-np.prod(1-x,axis=1);result['Borda']=x.mean(1)
 result['Lex B-first']=lexicographic(x,0);result['Lex E-first']=lexicographic(x,1)
 result['Lex B-first interval .05']=lexicographic(x,0,.05);result['Lex E-first interval .05']=lexicographic(x,1,.05)
 if include_pareto:
  z=pareto(x);depth=z['depth'];crowd=z['crowding'];crowdrank=np.zeros(len(x))
  for level in np.unique(depth):
   ids=np.flatnonzero(depth==level);crowdrank[ids]=(rankdata(crowd[ids],method='average')-.5)/len(ids)
  result['Pareto depth']=-depth.astype(float)
  result['Pareto percentile']=1-(rankdata(depth,method='average')-.5)/len(x)
  result['Pareto crowding']=-depth+.25*crowdrank
  result['Pareto ideal']=-depth+.25*(1-z['ideal_distance']/np.sqrt(2))
 return result

score=scores

def hypervolume(x,reference=(0.,0.)):
 x=np.maximum(np.asarray(x,float)-np.asarray(reference,float),0)
 if len(x)==0:return 0.
 order=np.argsort(x[:,0],kind='stable');a=x[order]
 y=np.maximum.accumulate(a[::-1,1])[::-1]
 return float(np.sum(np.diff(np.r_[0.,a[:,0]])*y))

def hypervolume_contributions(x,reference=(0.,0.)):
 x=np.asarray(x,float);total=hypervolume(x,reference)
 return np.maximum([total-hypervolume(np.delete(x,i,axis=0),reference) for i in range(len(x))],0)

def _gains(x,selected,reference):
 a=np.maximum(np.asarray(x,float)-np.asarray(reference),0)
 if len(selected)==0:return a.prod(1)
 front=a[np.asarray(selected)]
 depth,_=_pareto_sweep(front);front=np.unique(front[depth==1],axis=0);front=front[np.argsort(front[:,0])]
 left=np.r_[0.,front[:,0]];right=np.r_[front[:,0],np.inf];height=np.r_[front[:,1],0.]
 width=np.maximum(np.minimum(a[:,0,None],right)-left,0)
 return np.sum(width*np.maximum(a[:,1,None]-height,0),axis=1)

def _max_ties(val):
 return np.flatnonzero(np.isclose(val,np.max(val),rtol=0,atol=1e-12))

def _finish(states,n,k):
 sets=[np.asarray(s,int) for s in sorted(states)];prob=np.array([states[tuple(s)] for s in sets],float);prob/=prob.sum()
 allocation=np.zeros(n)
 for ids,p in zip(sets,prob):allocation[ids]+=p
 return dict(feasible=True,sets=sets,probabilities=prob,allocation=allocation,k=k,n=n,tie_handling='exact probability over uniform sequential tie choices')

def choose_set(x,k,method='HV greedy',reference=(0.,0.),epsilon=.5,seed=20261221,exact=None,max_states=20000):
 """Return feasible, sets, probabilities and marginal allocation.

For N <= 16 all sequential ties are enumerated exactly. Larger inputs use one
seeded trajectory, with exact uniform allocation over any zero-gain final fill.
Epsilon selectors return infeasible when fewer than k points meet the floor.
 """
 x=_x(x);n=len(x);k=int(k)
 if k<0 or k>n:return dict(feasible=False,sets=[],probabilities=np.array([]),allocation=np.zeros(n),k=k,n=n,tie_handling='infeasible budget')
 if k==0:return _finish({():1.},n,k)
 if exact is None:exact=n<=16
 aliases={'greedy':'HV greedy','environmental':'HV environmental','epsilon EFA':'Epsilon EFA','epsilon basin':'Epsilon basin'}
 method=aliases.get(method,method)
 if method in ['Epsilon EFA','Epsilon basin']:
  first,second=(0,1) if method=='Epsilon EFA' else (1,0)
  eligible=np.flatnonzero(x[:,first]>=epsilon)
  if len(eligible)<k:return dict(feasible=False,sets=[],probabilities=np.array([]),allocation=np.zeros(n),k=k,n=n,eligible=len(eligible),tie_handling='constraint leaves fewer than k eligible candidates')
  vals=x[eligible,second];cut=np.sort(vals)[-k];high=eligible[vals>cut];ties=eligible[np.isclose(vals,cut,rtol=0,atol=1e-12)];r=k-len(high)
  if math.comb(len(ties),r)<=max_states:
   states={tuple(sorted(np.r_[high,t])):1/math.comb(len(ties),r) for t in combinations(ties,r)}
   return _finish(states,n,k)
  allocation=np.zeros(n);allocation[high]=1;allocation[ties]=r/len(ties)
  return dict(feasible=True,sets=[],probabilities=np.array([]),allocation=allocation,k=k,n=n,tie_handling='exact marginal uniform boundary allocation; tie-set count exceeds enumeration cap')
 if method not in ['HV greedy','HV environmental']:raise ValueError(method)
 if exact:
  states={():1.} if method=='HV greedy' else {tuple(range(n)):1.}
  for step in range(k if method=='HV greedy' else n-k):
   nextstates={}
   for current,prob in states.items():
    if method=='HV greedy':
     gain=_gains(x,current,reference);gain[list(current)]=-np.inf;choices=_max_ties(gain)
    else:
     values=hypervolume_contributions(x[list(current)],reference);choices=np.asarray(current)[np.isclose(values,values.min(),rtol=0,atol=1e-12)]
    for c in choices:
     ids=tuple(sorted((*current,int(c)))) if method=='HV greedy' else tuple(i for i in current if i!=c)
     nextstates[ids]=nextstates.get(ids,0)+prob/len(choices)
   if len(nextstates)>max_states:raise RuntimeError('Exact set-state enumeration exceeds max_states')
   states=nextstates
  return _finish(states,n,k)
 rng=np.random.default_rng(seed)
 selected=[] if method=='HV greedy' else list(range(n))
 if method=='HV greedy':
  for _ in range(k):
   gain=_gains(x,selected,reference);gain[selected]=-np.inf;choices=_max_ties(gain)
   if gain[choices[0]]<=1e-14:
    remaining=np.setdiff1d(np.arange(n),selected);r=k-len(selected)
    allocation=np.zeros(n);allocation[selected]=1;allocation[remaining]=r/len(remaining)
    return dict(feasible=True,sets=[],probabilities=np.array([]),allocation=allocation,k=k,n=n,selection_path=selected.copy(),tie_handling='seeded positive-gain tie path, then exact uniform zero-gain fill')
   selected.append(int(rng.choice(choices)))
 else:
  removed=[]
  while len(selected)>k:
   sub=x[selected];depth,_=_pareto_sweep(sub);u,inverse,counts=np.unique(sub,axis=0,return_inverse=True,return_counts=True)
   zero=(depth>1)|(counts[inverse]>1)|np.any(sub<=np.asarray(reference),axis=1)
   if zero.any():choices=np.flatnonzero(zero)
   else:
    order=np.argsort(sub[:,0]);a=sub[order]-np.asarray(reference)
    contributions=(a[:,0]-np.r_[0.,a[:-1,0]])*(a[:,1]-np.r_[a[1:,1],0.])
    choices=order[np.isclose(contributions,contributions.min(),rtol=0,atol=1e-12)]
   remove=int(rng.choice(choices));removed.append(selected[remove]);del selected[remove]
 result=_finish({tuple(sorted(selected)):1.},n,k);result['tie_handling']='one seeded sequential tie trajectory for full computational set'
 if method=='HV environmental':result['elimination_order']=removed
 else:result['selection_path']=selected.copy()
 return result
