import unittest
from hess_discovery import generate_candidates, canonical_composition

class CompositionTests(unittest.TestCase):
    def test_reference_counts(self):
        frame = generate_candidates()
        self.assertEqual(len(frame), 3301)
        self.assertTrue(frame.Composition.is_unique)
        self.assertEqual(frame.groupby("n_metals").size().to_dict(), {5:792,6:924,7:792,8:495,9:220,10:66,11:12})
    def test_identity(self):
        self.assertEqual(canonical_composition("(Zr,Ti,Ta,Nb,Hf)C"), "(HfNbTaTiZr)C5")
    def test_domain_errors(self):
        for value in ["(HfNbTaTiAl)C5", "(HfNbTaTiZr)C4", "(HfNbTaTiTi)C5", "Hf2NbTaTiZrC5"]:
            with self.assertRaises(ValueError): canonical_composition(value)
    def test_custom_enumeration(self):
        frame=generate_candidates(["Hf","Mo","Nb","Ta","Ti","V","W","Zr","Sc","Y"],[8,9,10])
        self.assertEqual(len(frame),56)
