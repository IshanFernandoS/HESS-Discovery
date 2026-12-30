from base import DataTest
import unittest
import pandas as pd
import numpy as np
from hess_discovery import HESSDiscovery,generate_candidates
from hess_discovery.joint_selection import qr,CUTS

class ReferenceTests(DataTest):
    def test_numerical_reference(self):
        from hess_discovery.verify import verify
        result=verify(self.root)
        self.assertTrue(result.status.eq("PASS").all(),result.to_string())
    def test_all_threshold_budgets(self):
        f=pd.read_csv(self.root/"Supplementary_Data_1/screening/candidate_pool_scores.csv",float_precision="round_trip")
        saved=pd.read_csv(self.root/"Supplementary_Data_1/screening/outputs/all_order_threshold_budgets.csv")
        rows=[]
        for order,g in f.groupby("n_metals"):
            qb=qr(g.Basin_score);v=np.round(g.Predicted_EFA.to_numpy(),8)
            for ai,alpha in enumerate(CUTS):
                keep=qb<=alpha
                counts=(qr(v[keep])[:,None]<=CUTS[None,:]).sum(0) if keep.any() else np.zeros(40,int)
                for ei,count in enumerate(counts):rows.append((int(order),ai,ei,int(count)))
        generated=pd.DataFrame(rows,columns=["n_metals","rho_index","eta_index","sequential_selected_count"])
        a=generated.sort_values(["n_metals","rho_index","eta_index"]).reset_index(drop=True)
        b=saved.sort_values(["n_metals","rho_index","eta_index"]).reset_index(drop=True)
        np.testing.assert_array_equal(a.sequential_selected_count,b.sequential_selected_count)
        self.assertEqual(len(generated),7*1600)
    def test_custom_pool_is_explicit(self):
        model=HESSDiscovery.from_pretrained(self.root)
        candidates=generate_candidates(["Hf","Mo","Nb","Ta","Ti","V","W","Zr","Sc","Y"],[8,9,10])
        fixed=model.screen(candidates,predictions="frozen")
        custom=model.screen(candidates,pool="custom",predictions="frozen")
        np.testing.assert_array_equal(fixed.Predicted_EFA,custom.Predicted_EFA)
        self.assertTrue(np.any(abs(fixed.joint_index-custom.joint_index)>1e-12))
