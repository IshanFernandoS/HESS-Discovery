"""Independent finite-grid and tie tests requiring no model or experimental inputs."""
import unittest,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Supplementary_Data_1/screening'))
from joint_selection import CUTS,F0,qr,reconstruct
class Contract(unittest.TestCase):
 def test_grid(self):
  self.assertEqual(len(CUTS),40);self.assertEqual(CUTS[0],.05);self.assertEqual(CUTS[-1],.5);self.assertAlmostEqual(np.mean(CUTS)**2,F0,15)
 def test_tie_and_conditional_grid(self):
  b=np.array([5.,5.,3.,1.,0.]);e=np.array([1.,4.,4.,3.,8.]);counts=np.zeros(5)
  for alpha in CUTS:
   ranked=rankdata(-b,method='average');keep=np.where((ranked-.5)/5<=alpha)[0]
   for eta in CUTS:
    if len(keep):
     r=rankdata(-e[keep],method='average');counts[keep[(r-.5)/len(keep)<=eta]]+=1
  expected=(counts/1600-F0)/(1-F0)
  pool=pd.DataFrame({'n_metals':[5]*5,'Basin_score':b,'Predicted_EFA':e,'joint_index':expected,'efa_priority':1-(rankdata(-e)-.5)/5})
  result=reconstruct(pool)
  np.testing.assert_allclose(result.sequential_reconstructed,expected,atol=2e-12,rtol=0)
 def test_reference_ranking(self):np.testing.assert_allclose(qr([3,3,1]),[1/3,1/3,5/6])
if __name__=='__main__':unittest.main()
