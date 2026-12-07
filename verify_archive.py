"""Check the three release ZIPs or the manifests in their extracted directories."""
import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(manifest, check_zip=False):
    if not manifest.is_file():
        raise SystemExit(f"Missing {manifest.relative_to(ROOT)}")
    count = 0
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(None, 1)
        path = manifest.parent / name.lstrip("*")
        if not path.is_file():
            raise SystemExit(f"Missing {path.relative_to(ROOT)}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch for {path.relative_to(ROOT)}")
        if check_zip:
            with zipfile.ZipFile(path) as archive:
                bad = archive.testzip()
                if bad is not None:
                    raise SystemExit(f"CRC failure in {path.name}: {bad}")
        count += 1
    print(f"{manifest.relative_to(ROOT)}: {count} files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", action="store_true", help="check archive bytes and ZIP integrity before extraction")
    args = parser.parse_args()
    if args.zip:
        verify(ROOT / "SHA256SUMS.txt", check_zip=True)
    else:
        for number in (1, 2, 3):
            verify(ROOT / f"Supplementary_Data_{number}" / "SHA256SUMS.txt")
