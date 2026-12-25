"""Verify scalar definitions, exact integration identities and paired mask inputs."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from preference_common import *
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'01_method_implementation'));from mcdm import scores as reference

def main():
 rng=np.random.default_rng(20261221);x=rng.uniform(.001,.999,(55,2));names={'WSM':'WSM','WPM':'WPM','TOPSIS_fixed':'TOPSIS fixed','TOPSIS_vector':'TOPSIS vector','VIKOR':'VIKOR','Chebyshev':'Chebyshev'}
 x=np.vstack([x,[[0,1],[1,0],[0,0],[1,1]]])
 for w in [0,.01,.3,.5,.8,.99,1]:
  a=scores(x,w);b=reference(x,w,include_pareto=False)
  for k,n in names.items():np.testing.assert_allclose(a[k],b[n],rtol=0,atol=1e-12)
 full,raw,P,frame,focus=load()
 np.testing.assert_allclose(P[:,0],full['Basin percentile'],rtol=0,atol=1e-12)
 np.testing.assert_allclose(P[:,1],full['EFA percentile'],rtol=0,atol=1e-12)
 for order,g in full.groupby('n_metals'):
  f,I,f0=sequential(raw[g.index,0],raw[g.index,1]);np.testing.assert_allclose(I,full.loc[g.index,'Joint index'],rtol=0,atol=1e-12)
  assert np.isclose(f0,.075625)
  for profile in ['uniform','alpha_increasing','alpha_decreasing','eta_increasing','eta_decreasing']:
   f,I,f0=sequential(raw[g.index,0],raw[g.index,1],profile=profile);assert np.all((f>=-1e-14)&(f<=1+1e-14))
 exact=pd.read_csv(ROOT/'07_preference_robustness/linear_exact_expected_ranks.csv')
 for (distribution,order),g in exact.groupby(['distribution','n_metals']):
  n=len(g);np.testing.assert_allclose(g.exact_expected_rank.sum(),n*(n+1)/2,rtol=0,atol=1e-8);np.testing.assert_allclose(g.exact_first_probability.sum(),1,rtol=0,atol=1e-10)
 for f in (ROOT/'07_preference_robustness/rank_acceptability').glob('*.npz'):
  with np.load(f,allow_pickle=False) as z:
   p=z['probability'];np.testing.assert_allclose(p.sum(0,dtype=np.float64),1,rtol=0,atol=1e-6);np.testing.assert_allclose(p.sum(1,dtype=np.float64),1,rtol=0,atol=1e-6)
 for fraction in [.25,.5,.75,.9]:
  with np.load(ROOT/'08_candidate_pool_sensitivity'/f'deletion_masks_{fraction:.2f}.npz',allow_pickle=False) as z:
   masks=z['masks'];assert masks.shape==(1000,3301);assert masks[:,focus].all()
 back=pd.read_csv(ROOT/'08_candidate_pool_sensitivity/backbone_six_specimen_comparison.csv');assert (back.n_HEC9==4).all() and (back.n_HEC10==6).all()
 table=pd.read_csv(ROOT/'07_preference_robustness/measured_WSM_exact_rank_acceptability.csv')
 np.testing.assert_allclose(table.groupby(['distribution','Composition']).exact_rank_probability.sum(),1,rtol=0,atol=1e-12)
 print('Passed scalar API, original index, exact linear probability, rank histogram and paired deletion-mask checks.')
if __name__=='__main__':main()
