"""Verify supplementary data, optionally installing the three archives into this checkout."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parent
FOLDERS = [f"Supplementary_Data_{n}" for n in (1, 2, 3)]


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def entries(data):
    result = {}
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        checksum, name = line.split(None, 1)
        name = name.lstrip("*")
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
                or name != path.as_posix() or name in result):
            raise ValueError(f"Invalid manifest path: {name}")
        result[name] = checksum
    if not result:
        raise ValueError("Empty checksum manifest")
    return result


def verify_files(folder):
    manifest = folder / "SHA256SUMS.txt"
    records = entries(manifest.read_bytes())
    for name, checksum in records.items():
        with (folder / name).open("rb") as stream:
            if digest(stream) != checksum:
                raise ValueError(f"Checksum mismatch: {folder.name}/{name}")
    print(f"{folder.name}: {len(records)} files verified")


def stage_zip(path, stage):
    folder = path.stem
    with zipfile.ZipFile(path) as z:
        members = [item.filename for item in z.infolist() if not item.is_dir()]
        roots = [prefix for prefix in (folder + "/", f"{folder}/{folder}/")
                 if prefix + "SHA256SUMS.txt" in members]
        if len(roots) != 1 or len(set(members)) != len(members):
            raise ValueError(f"Unexpected archive layout: {path.name}")
        prefix = roots[0]
        manifest = z.read(prefix + "SHA256SUMS.txt")
        records = entries(manifest)
        if set(members) != {prefix + n for n in [*records, "SHA256SUMS.txt"]}:
            raise ValueError(f"Manifest coverage mismatch: {path.name}")
        for name in [*records, "SHA256SUMS.txt"]:
            output = stage / folder / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with z.open(prefix + name) as source, output.open("wb") as target:
                shutil.copyfileobj(source, target)
    verify_files(stage / folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", metavar="ZIP_DIRECTORY", type=Path,
                        help="verify and install the three ZIPs from this directory")
    args = parser.parse_args()
    if args.install is None:
        for folder in FOLDERS:
            verify_files(ROOT / folder)
        return
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for folder in FOLDERS:
            stage_zip(args.install / (folder + ".zip"), stage)
        files = [p for p in stage.rglob("*") if p.is_file()]
        for source in files:
            target = ROOT / source.relative_to(stage)
            if target.exists():
                with source.open("rb") as a, target.open("rb") as b:
                    if digest(a) != digest(b):
                        raise ValueError(f"Conflicting file: {target}. Use a fresh checkout.")
        for source in files:
            target = ROOT / source.relative_to(stage)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)


if __name__ == "__main__":
    main()
