"""Frozen eight-input Gaussian-mixture basin support without refitting."""
import numpy as np
import pandas as pd
import joblib
from .resources import supplementary, verify_model_resources
from .composition import canonical_composition

class BasinSupport:
    def __init__(self, data_root=None):
        verify_model_resources(data_root)
        root = supplementary(1, data_root) / "release_artifacts"
        self.geometry = joblib.load(root / "basin_geometry.joblib")
        self.inputs = pd.read_csv(root / "basin_inputs.csv", float_precision="round_trip")
        active = self.geometry["features"]
        if len(active) != 8 or "norm_rmis" in active:
            raise ValueError("The deployed model must contain exactly the eight active descriptors.")
        r = self.geometry["gmm"].predict_proba(self.geometry["scaler"].transform(self.inputs[active].to_numpy()))
        y = self.inputs.Exp_Phase.to_numpy()
        self.component_support = (r[y == 1].sum(axis=0) + 1) / (r[np.isfinite(y)].sum(axis=0) + 2)
        soft = r @ self.component_support
        terms = []
        for col in active:
            bins = pd.qcut(self.inputs[col], q=20, duplicates="drop", labels=False).to_numpy(int)
            occupied = np.unique(bins)
            means = np.array([soft[bins == i].mean() for i in occupied])
            smoothed = pd.Series(means).rolling(3, center=True, min_periods=1).mean().to_numpy()
            terms.append(smoothed[np.searchsorted(occupied, bins)])
        self.terms = np.asarray(terms).T
        self.scores = pd.Series(self.terms.mean(axis=1).round(8), index=self.inputs.Composition)

    def predict(self, compositions):
        """Evaluate supported identities using the unchanged reference calibration."""
        names = [canonical_composition(c) for c in compositions]
        missing = set(names) - set(self.scores.index)
        if missing:
            raise ValueError("Composition outside the calibrated reference domain.")
        return self.scores.loc[names].to_numpy()
