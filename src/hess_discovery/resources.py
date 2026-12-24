"""Explicit discovery of separately distributed scientific resources."""
from pathlib import Path
import os

def data_root(value=None):
    return Path(value or os.environ.get("HESS_DATA_ROOT", Path.home() / ".cache" / "hess-discovery")).expanduser().resolve()

def supplementary(number, root=None):
    folder = data_root(root) / f"Supplementary_Data_{number}"
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing {folder.name}. Install the original data archives with python -m hess_discovery.data.")
    return folder


def verify_model_resources(root=None):
    """Check the original model/input hashes without loading or fitting models."""
    import hashlib
    import json
    inventory = Path(__file__).resolve().parents[2] / "configs/scientific_artifact_hashes.json"
    rows = json.loads(inventory.read_text())
    for row in rows:
        if not row["path"].startswith("Supplementary_Data_1/"):
            continue
        path = data_root(root) / row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Frozen scientific resource checksum mismatch: " + row["path"])
