"""Checksum-verified optional resources for the frozen EFA benchmarks."""
from pathlib import Path
import argparse
import json
import os
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

from .data import digest
from .resources import data_root

SOURCE = Path(__file__).resolve().parents[2]


def install_blobs(archive, rows, cache):
    """Verify the complete content-addressed archive before installing any blob."""
    cache = Path(cache)
    hashes = {row["sha256"] for row in rows}
    expected = {"sha256/" + value for value in hashes}
    with zipfile.ZipFile(archive) as package:
        names = package.namelist()
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("Unexpected benchmark archive members")
        import hashlib
        for name in names:
            raw = package.read(name)
            if hashlib.sha256(raw).hexdigest() != name.split("/")[1]:
                raise ValueError("Benchmark resource checksum mismatch: " + name)
        cache.mkdir(parents=True, exist_ok=True)
        for value in hashes:
            target = cache / value
            if target.exists():
                if digest(target) != value:
                    raise ValueError("Cached benchmark checksum mismatch: " + value)
            else:
                target.write_bytes(package.read("sha256/" + value))


def ensure_resources(root=None):
    """Fetch only when the explicitly requested benchmark cache is incomplete."""
    root = data_root(root)
    rows = json.loads((SOURCE / "configs/benchmark_resources.json").read_text())
    cache = root / "benchmarks/sha256"
    hashes = {row["sha256"] for row in rows}
    if all((cache / value).is_file() for value in hashes):
        for value in hashes:
            if digest(cache / value) != value:
                raise ValueError("Cached benchmark checksum mismatch: " + value)
        return cache, rows
    settings = json.loads((SOURCE / "configs/benchmark_download.json").read_text())
    root.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="benchmark-", suffix=".zip", dir=root)
    try:
        with os.fdopen(handle, "wb") as output, urlopen(settings["url"], timeout=60) as response:
            shutil.copyfileobj(response, output)
        if Path(temporary).stat().st_size != settings["bytes"] or digest(temporary) != settings["sha256"]:
            raise ValueError("Benchmark download checksum mismatch")
        install_blobs(temporary, rows, cache)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return cache, rows


def stage_resources(work, root=None):
    """Materialize the original frozen identities only for benchmark execution."""
    cache, rows = ensure_resources(root)
    for row in rows:
        target = Path(work) / row["work_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(cache / row["sha256"], target)
        if digest(target) != row["sha256"]:
            raise ValueError("Working benchmark reference differs: " + row["work_path"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    cache, rows = ensure_resources(args.data_root)
    print(f"Verified {len(rows)} frozen references ({len(set(r['sha256'] for r in rows))} unique files) in {cache}")


if __name__ == "__main__":
    main()
