import unittest
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from hess_discovery.joint_selection import CUTS,F0,qr,calculate_joint_selection,rank_candidates

class SelectionTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(CUTS),40)
        self.assertEqual(CUTS[0],.05)
        self.assertEqual(CUTS[-1],.5)
        self.assertAlmostEqual(np.mean(CUTS)**2,F0,15)
    def test_average_boundary_ties(self):
        np.testing.assert_allclose(qr([3,3,1]),[1/3,1/3,5/6])
    def test_independent_finite_grid(self):
        # Numerical test vectors are not experimental measurements.
        b=np.array([5.,5.,3.,1.,0.]);e=np.array([1.,4.,4.,3.,8.]);counts=np.zeros(5)
        for alpha in CUTS:
            keep=np.where((rankdata(-b,method="average")-.5)/5<=alpha)[0]
            for eta in CUTS:
                if len(keep):
                    ranked=rankdata(-e[keep],method="average")
                    counts[keep[(ranked-.5)/len(keep)<=eta]]+=1
        pool=pd.DataFrame({"n_metals":[5]*5,"Basin_score":b,"Predicted_EFA":e})
        result=calculate_joint_selection(pool)
        np.testing.assert_allclose(result.joint_index,(counts/1600-F0)/(1-F0),rtol=0,atol=2e-12)
    def test_no_expected_answers_required(self):
        pool=pd.DataFrame({"n_metals":[5,5],"Basin_score":[.52,.55],"Predicted_EFA":[30.,40.]})
        self.assertTrue(np.isfinite(calculate_joint_selection(pool).joint_index).all())

    def test_index_rank_rounding(self):
        frame=pd.DataFrame({"n_metals":[5,5],"joint_index":[.100000000001,.1]})
        np.testing.assert_array_equal(rank_candidates(frame).selection_rank,[1.5,1.5])
