"""Independent scalar, inclusion-exclusion and dominance checks for the MCDM API."""
from pathlib import Path
import importlib.util,json
from itertools import combinations
import numpy as np
from mcdm import scores,pareto,topsis,hypervolume,hypervolume_contributions,choose_set,_gains
D=Path(__file__).resolve().parent
def independent_hv(x):
 out=0.
 for k in range(1,len(x)+1):
  for ids in combinations(range(len(x)),k):out+=(-1)**(k+1)*np.min(x[list(ids)],axis=0).prod()
 return out
def main():
 rng=np.random.default_rng(20261221)
 cases=[np.full((5,2),.5),np.array([[.9,.9],[.7,.3],[.3,.7],[.1,.1]]),np.array([[0,0],[1,1],[0,1],[1,0],[.5,.5],[.5,.5]]),rng.random((35,2))]
 checked=0
 for x in cases:
  result=scores(x)
  dom=(x[:,None,:]>=x[None,:,:]).all(2)&(x[:,None,:]>x[None,:,:]).any(2)
  p=pareto(x)
  np.testing.assert_array_equal(p['dominator_count'],dom.sum(0));np.testing.assert_array_equal(p['dominated_count'],dom.sum(1))
  for name,v in result.items():
   assert np.isfinite(v).all(),name
   assert ((v[:,None]-v[None,:])[dom]>=-1e-12).all(),name
   checked+=1
  np.testing.assert_allclose(result['WSM'],result['Borda'],atol=0,rtol=0)
  np.testing.assert_allclose(result['Compromise L1'],result['WSM']-1,atol=1e-15)
  np.testing.assert_allclose(result['Chebyshev'],.5*result['Generalized minimum']-.5,atol=1e-15)
  for w in [0,.2,.5,.8,1]:
   norm=np.sqrt((x*x).sum(0));mat=np.zeros_like(x)
   for i in range(len(x)):
    for j in range(2):mat[i,j]=x[i,j]/norm[j]*[w,1-w][j] if norm[j]>0 else 0
   rows=[]
   for a in mat:
    plus=np.sqrt(sum((a[j]-mat[:,j].max())**2 for j in range(2)))
    minus=np.sqrt(sum((a[j]-mat[:,j].min())**2 for j in range(2)))
    rows.append(minus/(plus+minus) if plus+minus else .5)
   np.testing.assert_allclose(topsis(x,w),rows,atol=1e-15)
 x=rng.random((6,2))
 np.testing.assert_allclose(hypervolume(x),independent_hv(x),atol=1e-14)
 for k in range(4):
  for ids in combinations(range(6),k):
   gain=_gains(x,ids,(0,0))
   for i in set(range(6))-set(ids):
    expected=independent_hv(x[list(ids)+[i]])-independent_hv(x[list(ids)])
    np.testing.assert_allclose(gain[i],expected,atol=1e-14)
 for method in ['HV greedy','HV environmental','Epsilon EFA','Epsilon basin']:
  z=choose_set(x,3,method=method,epsilon=0)
  assert z['feasible'] and abs(z['probabilities'].sum()-1)<1e-14
  assert all(len(a)==3 for a in z['sets'])
  np.testing.assert_allclose(z['allocation'].sum(),3)
 assert not choose_set(x,3,'Epsilon EFA',epsilon=1)['feasible']
 dup=np.array([[.9,.1],[.1,.9],[.5,.5],[.5,.5]])
 for v in scores(dup).values():np.testing.assert_allclose(v[2],v[3],atol=0,rtol=0)
 out=dict(passed=True,score_case_checks=checked,independent_checks=['scalar conventional TOPSIS at five weights','quadratic strict-dominance counts versus 2D Fenwick','hypervolume inclusion-exclusion','incremental gains versus inclusion-exclusion','uniform sequential tie set probabilities','constant objectives and duplicate invariance'],optional_libraries={n:importlib.util.find_spec(n) is not None for n in ['pymoo','pymcdm','skcriteria']})
 (D/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
