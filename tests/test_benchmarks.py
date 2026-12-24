"""Optional benchmark resources remain independent of ordinary screening."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from hess_discovery import benchmarks


class BenchmarkResourcesTests(unittest.TestCase):
    def test_unique_storage_preserves_distinct_identities(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = b"unchanged frozen model"
            value = hashlib.sha256(raw).hexdigest()
            rows = [{"sha256": value}, {"sha256": value}]
            archive = root / "models.zip"
            with zipfile.ZipFile(archive, "w") as package:
                package.writestr("sha256/" + value, raw)
            benchmarks.install_blobs(archive, rows, root / "cache")
            self.assertEqual(list((root / "cache").iterdir()), [root / "cache" / value])
            self.assertEqual((root / "cache" / value).read_bytes(), raw)

    def test_corrupted_blob_rejected_before_installation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            value = hashlib.sha256(b"original").hexdigest()
            with zipfile.ZipFile(root / "models.zip", "w") as package:
                package.writestr("sha256/" + value, b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                benchmarks.install_blobs(root / "models.zip", [{"sha256": value}], root / "cache")
            self.assertFalse((root / "cache").exists())

    def test_unlisted_archive_member_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with zipfile.ZipFile(root / "models.zip", "w") as package:
                package.writestr("../escape", b"invalid")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                benchmarks.install_blobs(root / "models.zip", [], root / "cache")

    def test_valid_cache_needs_no_network(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = json.loads((benchmarks.SOURCE / "configs/benchmark_resources.json").read_text())
            hashes = {row["sha256"] for row in rows}
            cache = root / "benchmarks/sha256"
            cache.mkdir(parents=True)
            for value in hashes:
                (cache / value).write_bytes(b"fixture")
            with patch.object(benchmarks, "digest", side_effect=lambda p: p.name), patch.object(benchmarks, "urlopen") as fetch:
                actual, returned = benchmarks.ensure_resources(root)
            self.assertEqual(actual, cache)
            self.assertEqual(returned, rows)
            fetch.assert_not_called()

    def test_corrupted_cache_is_not_silently_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = json.loads((benchmarks.SOURCE / "configs/benchmark_resources.json").read_text())
            cache = root / "benchmarks/sha256"
            cache.mkdir(parents=True)
            for row in rows:
                (cache / row["sha256"]).write_bytes(b"corrupted")
            with patch.object(benchmarks, "urlopen") as fetch:
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    benchmarks.ensure_resources(root)
            fetch.assert_not_called()
