import os
import unittest
from pathlib import Path
from hess_discovery.resources import data_root

class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = data_root()
        if not (cls.root / "Supplementary_Data_1/release_artifacts").is_dir():
            raise unittest.SkipTest("BLOCKED_BY_MISSING_DATA: install the original supplementary archives")
