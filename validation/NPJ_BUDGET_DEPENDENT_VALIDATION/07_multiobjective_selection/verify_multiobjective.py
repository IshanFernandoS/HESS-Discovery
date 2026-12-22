"""Independent arithmetic checks for exact subset budgets and weighted pairs."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT));from budget_engine import masks,choose
from run_multiobjective import hv,pareto

def inclusion_exclusion(points,reference):
 p=np.maximum(np.asarray(points)-reference,0);result=0.
 for k in range(1,len(p)+1):
  for ix in combinations(range(len(p)),k):result+=(-1)**(k+1)*np.min(p[list(ix)],axis=0).prod()
 return result

def main():
 p=pd.read_csv(H/'pareto_membership.csv')
 maximum=0.;checks=0
 for cohort,g in p.groupby('cohort'):
  a=g[['r_min','evenness']].to_numpy()
  assert pareto(a).sum()==1
  for ref in [(0,0),(0,.8),(0,.9)]:
   for k in range(1,len(g)+1):
    for row in masks(len(g),k):
     v=a[row.astype(bool)];error=abs(hv(v,ref)-inclusion_exclusion(v,np.asarray(ref)))
     maximum=max(maximum,error);checks+=1
  np.testing.assert_array_equal(a.min(1),a[:,0])
 q=choose(masks(4,2),[3,2,2,1]);assert len(q)==2 and q[:,0].all() and not q[:,3].any()
 perf=pd.read_csv(H/'multiobjective_budget_performance.csv')
 assert perf.regret.min()>-1e-12
 for cohort,g in perf[perf.metric.eq('hypervolume_0_0')&perf.scenario.eq('unrestricted')].groupby('cohort'):
  np.testing.assert_allclose(g.oracle_value,g.oracle_value.iloc[0],rtol=0,atol=1e-12)
  full=g[g.k==g.n];np.testing.assert_allclose(full.regret,0,rtol=0,atol=1e-12)
 detail=pd.read_csv(ROOT/'05_ndcg_and_pairwise/pairwise_records.csv.gz')
 summary=pd.read_csv(ROOT/'05_ndcg_and_pairwise/weighted_pairwise_concordance.csv')
 for keys,g in detail.groupby(['cohort','endpoint','method']):
  g=g[~g.same_chemistry&~g.experimental_tie]
  s=summary[(summary.cohort==keys[0])&(summary.endpoint==keys[1])&(summary.method==keys[2])&summary.scope.eq('all')&summary.indifference.eq('exact_outcome')].iloc[0]
  assert len(g)==s.eligible_pairs
  if len(g):
   np.testing.assert_allclose(g.credit.mean(),s.concordance,rtol=0,atol=1e-12)
   np.testing.assert_allclose(np.average(g.credit,weights=g.absolute_outcome_difference),s.weighted_concordance,rtol=0,atol=1e-12)
 assert maximum<1e-12
 print(f'Verified {checks} hypervolumes against inclusion-exclusion, maximum absolute difference {maximum:.3g}. All tie-subset and weighted-pair arithmetic checks passed.')
if __name__=='__main__':main()
