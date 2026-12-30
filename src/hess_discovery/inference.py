"""Actual pretrained graph-local EFA inference; no frozen-prediction substitution."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from .resources import supplementary, verify_model_resources
from .composition import canonical_composition
from .gnn import DeployedEncoder, graph

class EFAPredictor:
    def __init__(self, data_root=None):
        verify_model_resources(data_root)
        art = supplementary(1, data_root) / "release_artifacts"
        checkpoint = art / "finetuned_checkpoint.pth"
        expected = json.loads((art / "run_summary.json").read_text())["selected_sha256"]
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
            raise ValueError("Selected checkpoint checksum mismatch.")
        torch.set_num_threads(1)
        features = pd.read_csv(art / "element_features.csv", index_col="element")
        self.lookup = {e: row.to_numpy(dtype=np.float32) for e, row in features.iterrows()}
        self.model = DeployedEncoder()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.eval()

    def predict(self, compositions):
        """Predict EFA in (eV atom^-1)^-1 using the archived individual-graph path."""
        with torch.no_grad():
            return np.array([float(self.model(graph(canonical_composition(c), self.lookup)).item()) for c in compositions])
