from base import DataTest
from hess_discovery import HESSDiscovery,generate_candidates
import numpy as np

class DescriptorTests(DataTest):
    def test_source_and_deposited_profiles(self):
        model=HESSDiscovery.from_pretrained(self.root)
        candidates=generate_candidates()
        archived=model.calculate_descriptors(candidates).set_index("Composition")
        raw=model.calculate_descriptors(candidates,source="source_lookup").set_index("Composition")
        msi="Metastable Segregation Index"
        seven=[c for c in raw.columns if c!=msi]
        np.testing.assert_allclose(raw[seven],archived[seven],rtol=0,atol=1e-8)
        # Preserve and disclose the existing difference; this is not MSI agreement.
        self.assertEqual(int((~np.isclose(raw[msi],archived[msi],rtol=0,atol=1e-8)).sum()),71)
