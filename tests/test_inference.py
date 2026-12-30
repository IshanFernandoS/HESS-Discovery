from base import DataTest
import unittest
import numpy as np,pandas as pd
from hess_discovery import HESSDiscovery,generate_candidates

class InferenceTests(DataTest):
    def test_deployed_predictions(self):
        try: import torch,torch_geometric,pymatgen
        except ImportError as e: raise unittest.SkipTest("BLOCKED_BY_DEPENDENCY: "+str(e))
        model=HESSDiscovery.from_pretrained(self.root)
        old=pd.read_csv(self.root/"Supplementary_Data_1/screening/candidate_pool_scores.csv",float_precision="round_trip")
        values=model.predict_efa(generate_candidates())
        np.testing.assert_allclose(values,old.Predicted_EFA,rtol=0,atol=5e-4)
        from hess_discovery.joint_selection import calculate_joint_selection
        fresh=calculate_joint_selection(old.assign(Predicted_EFA=values).drop(columns=["joint_index","efa_priority"]))
        np.testing.assert_allclose(fresh.joint_index,old.joint_index,rtol=0,atol=1e-12)
