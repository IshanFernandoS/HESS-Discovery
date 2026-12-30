"""Synthetic archives test installation safety, not published numerical results."""
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings
import zipfile
from hess_discovery.data import install_supplementary, verify_supplementary


class ArchiveTests(unittest.TestCase):
    def archive(self, directory, prefix='', extra=(), manifest=None):
        path = Path(directory) / 'Supplementary_Data_1.zip'
        payload = b'synthetic fixture\n'
        text = manifest if manifest is not None else hashlib.sha256(payload).hexdigest() + '  data/example.txt\n'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr(prefix + 'data/example.txt', payload)
                z.writestr(prefix + 'SHA256SUMS.txt', text)
                for name, value in extra:
                    z.writestr(name, value)
        return path

    def test_journal_archives(self):
        from unittest.mock import patch
        payload = b"test data"
        folder = "Supplementary_Data_1"
        inventory = {folder: {"data/item.csv": [hashlib.sha256(payload).hexdigest()]}}
        with patch("hess_discovery.supplementary_files.RELEASE_FILES", inventory):
            for prefix in ("", folder + "/", folder + "/" + folder + "/"):
                with self.subTest(prefix=prefix), TemporaryDirectory() as tmp:
                    archive = Path(tmp) / (folder + ".zip")
                    root = Path(tmp) / "installed"
                    for files in ({}, {"data/item.csv": b"changed"},
                                  {"data/item.csv": payload, "extra": b""}):
                        with zipfile.ZipFile(archive, "w") as z:
                            for name, value in files.items():
                                z.writestr(prefix + name, value)
                        with self.assertRaises(ValueError):
                            install_supplementary(tmp, root, (1,))
                        self.assertFalse((root / folder).exists())
                    with zipfile.ZipFile(archive, "w") as z:
                        z.writestr(prefix + "data/item.csv", payload)
                    install_supplementary(tmp, root, (1,))
                    self.assertEqual(verify_supplementary(root, (1,)), 1)
                    (root / folder / "data/item.csv").write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        verify_supplementary(root, (1,))

    def test_supported_layouts(self):
        for prefix in ['', 'Supplementary_Data_1/', 'Supplementary_Data_1/Supplementary_Data_1/']:
            with self.subTest(prefix=prefix), TemporaryDirectory() as tmp:
                self.archive(tmp, prefix)
                root = Path(tmp) / 'installed'
                install_supplementary(tmp, root, (1,))
                self.assertEqual(verify_supplementary(root, (1,)), 1)
                install_supplementary(tmp, root, (1,))

    def test_macos_metadata_does_not_change_payload_verification(self):
        from unittest.mock import patch
        payload = b"test data"
        folder = "Supplementary_Data_1"
        inventory = {folder: {"data/item.csv": [hashlib.sha256(payload).hexdigest()]}}
        with patch("hess_discovery.supplementary_files.RELEASE_FILES", inventory):
            with TemporaryDirectory() as tmp:
                archive = Path(tmp) / (folder + ".zip")
                root = Path(tmp) / "installed"
                def write_archive(value):
                    with zipfile.ZipFile(archive, "w") as z:
                        z.writestr(folder + "/data/item.csv", value)
                        z.writestr(folder + "/.DS_Store", b"metadata")
                        z.writestr(folder + "/data/.DS_Store", b"metadata")
                        z.writestr("__MACOSX/" + folder + "/._data", b"metadata")
                write_archive(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    install_supplementary(tmp, root, (1,))
                self.assertFalse((root / folder).exists())
                write_archive(payload)
                install_supplementary(tmp, root, (1,))
                self.assertEqual(verify_supplementary(root, (1,)), 1)
                self.assertEqual(
                    {p.relative_to(root / folder).as_posix()
                     for p in (root / folder).rglob("*") if p.is_file()},
                    {"data/item.csv", "SHA256SUMS.txt"},
                )

    def test_reference_installer_supported_layouts(self):
        path=Path(__file__).resolve().parents[1]/'validation/reference/verify_archive.py'
        spec=importlib.util.spec_from_file_location('reference_archive_verification',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for prefix in ['', 'Supplementary_Data_1/', 'Supplementary_Data_1/Supplementary_Data_1/']:
            with self.subTest(prefix=prefix), TemporaryDirectory() as tmp:
                archive=self.archive(tmp,prefix)
                module.stage_zip(archive,Path(tmp)/'staged')
                self.assertTrue((Path(tmp)/'staged/Supplementary_Data_1/data/example.txt').is_file())

    def test_symlink_member_rejected(self):
        with TemporaryDirectory() as tmp:
            manifest=hashlib.sha256(b'synthetic fixture\n').hexdigest()+'  data/example.txt\n'
            manifest+=hashlib.sha256(b'outside.txt').hexdigest()+'  linked.txt\n'
            archive=self.archive(tmp,manifest=manifest)
            link=zipfile.ZipInfo('linked.txt')
            link.create_system=3
            link.external_attr=(0o120777 << 16)
            with zipfile.ZipFile(archive,'a') as z:
                z.writestr(link,'outside.txt')
            with self.assertRaisesRegex(ValueError,'Symbolic links'):
                install_supplementary(tmp,Path(tmp)/'installed',(1,))

    def test_invalid_archives(self):
        cases = {
            'duplicate': [('data/example.txt', b'other')],
            'ambiguous_root': [('Supplementary_Data_1/SHA256SUMS.txt', b'')],
            'unlisted': [('extra.txt', b'not listed')],
            'traversal': [('../outside.txt', b'bad')],
            'absolute': [('/outside.txt', b'bad')],
            'windows_absolute': [('C:/outside.txt', b'bad')],
            'backslash': [('data\\outside.txt', b'bad')],
        }
        for label, extra in cases.items():
            with self.subTest(case=label), TemporaryDirectory() as tmp:
                self.archive(tmp, extra=extra)
                with self.assertRaises(ValueError):
                    install_supplementary(tmp, Path(tmp)/'installed', (1,))

    def test_corrupt_or_incomplete_manifest(self):
        for manifest in ['', 'invalid  data/example.txt\n', '0'*64+'  data/example.txt\n',
                         '0'*64+'  ../outside.txt\n', '0'*64+'  missing.txt\n']:
            with self.subTest(manifest=manifest), TemporaryDirectory() as tmp:
                self.archive(tmp, manifest=manifest)
                with self.assertRaises(ValueError):
                    install_supplementary(tmp, Path(tmp)/'installed', (1,))
                self.assertFalse((Path(tmp)/'installed/Supplementary_Data_1/data/example.txt').exists())

    def test_conflict_preserves_existing_file(self):
        with TemporaryDirectory() as tmp:
            self.archive(tmp)
            root = Path(tmp)/'installed'
            target = root/'Supplementary_Data_1/data/example.txt'
            target.parent.mkdir(parents=True)
            target.write_bytes(b'preserve me')
            with self.assertRaises(ValueError):
                install_supplementary(tmp, root, (1,))
            self.assertEqual(target.read_bytes(), b'preserve me')
