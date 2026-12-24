"""Install and verify the unchanged supplementary and validation inputs."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import re
import shutil
import zipfile
from .resources import data_root

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def safe_path(name):
    p = PurePosixPath(name)
    if not name or name == "." or p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name or name != p.as_posix():
        raise ValueError("Invalid resource path: " + name)
    return p

def manifest_entries(text):
    rows = []
    for line in text.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        if not re.fullmatch(r"[0-9a-fA-F]{64}", h):
            raise ValueError("Invalid SHA-256 checksum.")
        name = name.lstrip("*")
        safe_path(name)
        rows.append({"path": name, "sha256": h})
    if not rows:
        raise ValueError("Empty checksum manifest.")
    if len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Duplicate checksum entries.")
    return rows

def put(payload, destination, expected=None):
    destination = Path(destination)
    h = hashlib.sha256(payload).hexdigest()
    if expected is not None and h != expected:
        raise ValueError("Resource checksum mismatch: " + destination.name)
    if destination.exists():
        if digest(destination) != h:
            raise ValueError("Existing resource differs and was preserved: " + str(destination))
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)

def install_supplementary(archives, root=None, numbers=(1, 2, 3)):
    """Verify root-level, single-directory and double-directory ZIP layouts."""
    target = data_root(root)
    for number in numbers:
        folder = f"Supplementary_Data_{number}"
        if not (target / folder).resolve().is_relative_to(target.resolve()):
            raise ValueError("Supplementary directory escapes data root.")
        with zipfile.ZipFile(Path(archives) / (folder + ".zip")) as z:
            names = z.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive members.")
            for item in z.infolist():
                safe_path(item.filename.rstrip("/") if item.is_dir() else item.filename)
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Symbolic links are not supported.")
            roots = [p for p in ("", folder + "/", folder + "/" + folder + "/") if p + "SHA256SUMS.txt" in names]
            if len(roots) != 1:
                raise ValueError("Unexpected supplementary archive structure.")
            prefix = roots[0]
            text = z.read(prefix + "SHA256SUMS.txt")
            rows = manifest_entries(text)
            members = [item.filename for item in z.infolist() if not item.is_dir()]
            expected = {prefix + row["path"] for row in rows} | {prefix + "SHA256SUMS.txt"}
            if len(set(members)) != len(members) or set(members) != expected:
                raise ValueError("Supplementary manifest coverage mismatch.")
            # Preflight every checksum and conflict before writing this archive.
            for row in rows:
                payload = z.read(prefix + row["path"])
                if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                    raise ValueError("Resource checksum mismatch: " + row["path"])
                destination = target / folder / row["path"]
                base = (target / folder).resolve()
                if not destination.resolve().is_relative_to(base):
                    raise ValueError("Extraction path escapes data root.")
                if destination.exists() and digest(destination) != row["sha256"]:
                    raise ValueError("Existing resource differs and was preserved: " + str(destination))
            manifest = target / folder / "SHA256SUMS.txt"
            if not manifest.resolve().is_relative_to((target / folder).resolve()):
                raise ValueError("Checksum manifest escapes data root.")
            if manifest.exists() and digest(manifest) != hashlib.sha256(text).hexdigest():
                raise ValueError("Existing checksum manifest differs and was preserved.")
            for row in rows:
                put(z.read(prefix + row["path"]), target / folder / row["path"], row["sha256"])
            put(text, target / folder / "SHA256SUMS.txt")

def verify_supplementary(root=None, numbers=(1, 2, 3)):
    count = 0
    for number in numbers:
        folder = data_root(root) / f"Supplementary_Data_{number}"
        for row in manifest_entries((folder / "SHA256SUMS.txt").read_bytes()):
            if digest(folder / row["path"]) != row["sha256"]:
                raise ValueError("Supplementary checksum mismatch: " + row["path"])
            count += 1
    return count

def install_validation(archive, root=None):
    """Install the existing companion package using its deposited JSON manifest."""
    target = data_root(root)
    with zipfile.ZipFile(archive) as z:
        name = next((n for n in z.namelist() if n.endswith("validation/DATA_MANIFEST.json")), None)
        if name is None:
            raise ValueError("Missing validation/DATA_MANIFEST.json.")
        prefix = name[:-len("validation/DATA_MANIFEST.json")]
        text = z.read(name)
        rows = json.loads(text)
        for row in rows:
            safe_path(row["path"])
            put(z.read(prefix + row["path"]), target / row["path"], row["sha256"])
        put(text, target / "validation/DATA_MANIFEST.json")

def install_observation(archive, root=None):
    """Install only the frozen inputs needed for paired observation sensitivity."""
    config = Path(__file__).resolve().parents[2] / "configs/observation_inputs.json"
    settings = json.loads(config.read_text())
    target = data_root(root) / "validation/NPJ_PAIRED_LOCO_VALIDATION"
    with zipfile.ZipFile(archive) as z:
        for row in settings["files"]:
            safe_path(row["path"])
            put(z.read(settings["archive_prefix"] + "/" + row["path"]), target / row["path"], row["sha256"])
    import numpy as np
    scores = np.load(target / "01_input_inventory/frozen_measured_priorities.npz")
    assert scores["scores"].shape == (5000, 20, 9)
    assert np.array_equal(scores["draw_ids"], np.arange(5000))
    assert np.array_equal(scores["sampling_seed"], np.repeat([11, 23, 42, 71, 101], 1000))
    assert len(set(scores["record_ids"].tolist())) == 9

def import_directory(source, root=None):
    """Import checksum-listed inputs from an existing installed data directory."""
    source = Path(source)
    target = data_root(root)
    for number in (1, 2, 3):
        folder = f"Supplementary_Data_{number}"
        text = (source / folder / "SHA256SUMS.txt").read_bytes()
        for row in manifest_entries(text):
            put((source / folder / row["path"]).read_bytes(), target / folder / row["path"], row["sha256"])
        put(text, target / folder / "SHA256SUMS.txt")
    config = Path(__file__).resolve().parents[2] / "configs"
    rows = json.loads((config / "validation_inputs.json").read_text())
    for row in rows:
        path = source / row["path"]
        if path.is_file():
            put(path.read_bytes(), target / row["path"], row["sha256"])
    settings = json.loads((config / "observation_inputs.json").read_text())
    for row in settings["files"]:
        path = source / "validation/NPJ_PAIRED_LOCO_VALIDATION" / row["path"]
        if path.is_file():
            put(path.read_bytes(), target / "validation/NPJ_PAIRED_LOCO_VALIDATION" / row["path"], row["sha256"])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--datasets", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    p.add_argument("--supplementary", type=Path, help="Directory containing the original three ZIPs")
    p.add_argument("--validation", type=Path, help="Existing companion validation-data ZIP")
    p.add_argument("--observation", type=Path, help="Full paired LOCO reproducibility ZIP")
    p.add_argument("--from-directory", type=Path, help="Existing installed supplementary and validation inputs")
    a = p.parse_args()
    if a.supplementary:
        install_supplementary(a.supplementary, a.root, a.datasets)
    if a.validation:
        install_validation(a.validation, a.root)
    if a.observation:
        install_observation(a.observation, a.root)
    if a.from_directory:
        import_directory(a.from_directory, a.root)
    print("Verified", verify_supplementary(a.root, a.datasets), "original supplementary files in", data_root(a.root))

if __name__ == "__main__":
    main()
