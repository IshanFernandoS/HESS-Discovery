"""Independent analytical checks of exact shortlist calculations."""
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.stats import spearmanr
from budget_engine import masks,choose,feasible,stats,oracle_weights
R=Path(__file__).resolve().parent
def main():
 # Nonlinear expectation over a tied boundary must differ from the minimum of a weighted vector.
 y=np.array([0.,.3,1.]);z=masks(3,2)
 assert len(z)==3
 np.testing.assert_allclose(stats(z,y)['worst'],.1)
 np.testing.assert_allclose(stats(z,y)['median'],(0+.3+1)/3)
 for n in range(2,13):
  for k in range(1,n+1):
   z=masks(n,k);assert len(z)==__import__('math').comb(n,k)
   np.testing.assert_allclose(z.mean(0),k/n,atol=1e-12)
   score=np.arange(n,dtype=float);a=choose(z,score);b=choose(z,np.exp(score))
   np.testing.assert_array_equal(a,b)
 d=pd.read_csv(R/'03_budget_performance/all_budget_metrics.csv')
 rnd=d[(d.scenario=='unrestricted')&(d.method=='Random')]
 np.testing.assert_allclose(rnd.recovery,rnd.k/rnd.N,atol=1e-12)
 oracle=d[d.method=='Oracle'];np.testing.assert_allclose(oracle.regret,0,atol=1e-12)
 np.testing.assert_allclose(d[d.k==d.N].regret,0,atol=1e-12)
 primary=d[(d.cohort=='B_complete_vector_retention9')&(d.scenario=='unrestricted')&(d.endpoint=='retention')]
 for m,val in [('Joint index',.659),('Raw EFA',.639),('EFA percentile',.5456666666666666)]:
  np.testing.assert_allclose(primary[(primary.method==m)&(primary.k==3)]['mean'],val,rtol=0,atol=1e-12)
 eq=json.loads((R/'09_disagreement_analysis/practical_equivalence.json').read_text())
 assert eq['first_seven_same_order'] and eq['joint_geometric_different_budgets']==[8]
 f=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv')
 assert len(f)==12 and f.Composition.nunique()==11 and f.N_eff_over_n.notna().sum()==11
 assert f.endpoint_classification.eq('complete_vector_minimum').sum()==9
 assert (f.N_eff_over_n.dropna()<=1).all()
 assert (d.regret>=-1e-12).all()
 result={'passed':True,'candidate_universe':3301,'reports':12,'chemistries':11,'primary_complete_vectors':9,'evenness_vectors':11,'analytical_subset_tests':77,'uniform_tie_nonlinear_test':'passed','random_recovery_k_over_N':'passed','oracle_regret':'zero','primary_k3_checks':'passed','geometric_first7':'identical','geometric_changed_budgets':[8]}
 (R/'14_reproducibility/verification.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
