# Filter-1 fitting steps of the project script (figure and report steps omitted).
# It imports modules from the original project workspace (e.g. validations.*) that
# are not part of this deposit, so it does not run here. verify_models.py reproduces
# the deposited Filter-1 scores from release_artifacts/basin_geometry.joblib.
"""Eight-input Filter-1 fit: radius mismatch is excluded before scaling and Gaussian-mixture fitting.

The settings are listed in release_artifacts/filter1_fit_settings.json.
"""
from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd

from generate_figure2 import HERE, ROOT, midrank
sys.path.insert(0, str(ROOT))
from validations.manuscript_basin import load_descriptor_table, descriptor_feature_columns, fit_gmm_posterior, compute_equation_basin_scores

OUT = HERE / "filter1_eight_input"
SOURCE = HERE / "inputs"
DROP = "norm_rmis"
CUTS = np.linspace(.05, .50, 40)
F0 = .075625


def soft_basin(fitted, label_mask=None):
    """Soft component support and the mean of the eight marginal-evidence terms."""
    df = fitted.df.copy()
    y = df.Exp_Phase.to_numpy()
    mask = np.isfinite(y) if label_mask is None else np.asarray(label_mask, bool)
    assert mask.sum() >= 2 and set(np.unique(y[mask])) == {0., 1.}
    r = fitted.responsibilities
    single = r[mask & (y == 1)].sum(axis=0)
    multi = r[mask & (y == 0)].sum(axis=0)
    component_support = (single + 1) / (single + multi + 2)
    df["P_single"] = r @ component_support
    scores, bands = compute_equation_basin_scores(df, fitted.feature_cols, 20, 3)
    assert len(fitted.feature_cols) == 8 and DROP not in fitted.feature_cols
    assert scores.n_evidence.eq(8).all()
    return scores.set_index("Composition"), bands, pd.DataFrame({
        "component": np.arange(len(single)), "single_mass": single,
        "multi_mass": multi, "label_mass": single + multi,
        "soft_support": component_support})


def grid_frequency(frame):
    q_b = midrank(frame.Basin_score)
    efa = frame.Predicted_EFA.to_numpy()
    events = np.zeros(len(frame), dtype=int)
    retained_counts = np.zeros(len(frame), dtype=int)
    for rho in CUTS:
        keep = q_b <= rho
        retained_counts += keep
        if keep.any():
            q_e = midrank(efa[keep])
            events[keep] += (q_e[:, None] <= CUTS).sum(axis=1)
    return (events / 1600 - F0) / (1 - F0), retained_counts / 40


def score_pool(basin):
    meta = pd.read_csv(SOURCE / "all_candidate_scores.csv")[["Composition", "n_metals", "Predicted_EFA"]]
    pool = meta.merge(basin[["P_single", "Basin_score"]].reset_index(), on="Composition", validate="one_to_one")
    for order, g in pool.groupby("n_metals"):
        f, f3 = grid_frequency(g)
        pool.loc[g.index, "joint_index"] = f
        pool.loc[g.index, "filter1_pass_fraction"] = f3
        pool.loc[g.index, "basin_rank"] = g.Basin_score.rank(ascending=False, method="min")
        pool.loc[g.index, "pool_size"] = len(g)
        pool.loc[g.index, "basin_priority"] = 1 - midrank(g.Basin_score)
    assert pool.joint_index.notna().all()
    return pool


def main():
    OUT.mkdir(exist_ok=True)
    data = load_descriptor_table()
    all_features = descriptor_feature_columns(data)
    features = [x for x in all_features if x != DROP]
    assert len(all_features) == 9 and len(features) == 8 and DROP not in features
    fit_path = OUT / "fitted_basin_8input.joblib"
    if fit_path.exists():
        cached = joblib.load(fit_path)
        fitted = cached["result"]
        assert fitted.feature_cols == features and cached["removed_input"] == DROP
        print("Loading eight-input GMM fit", flush=True)
    else:
        print("Starting BIC GMM search on the eight active inputs", flush=True)
        fitted = fit_gmm_posterior(data, features, seed=42, calibrate=False)
        joblib.dump({"result": fitted, "removed_input": DROP}, fit_path)
    basin, bands, components = soft_basin(fitted)
    basin.to_csv(OUT / "basin_scores_8input_soft.csv")
    bands.to_csv(OUT / "evidence_bands_8input.csv", index=False)
    components.to_csv(OUT / "component_support_8input.csv", index=False)
    fitted.search_results.to_csv(OUT / "gmm_bic_search.csv", index=False)
    score_pool(basin).to_csv(OUT / "all_candidate_scores_8input.csv", index=False)
    settings = dict(removed_before_fit=DROP, active_features=features, best_params=fitted.best,
                    soft_mapping="unit symmetric pseudocounts; no isotonic calibration",
                    evidence="20 bins; three-bin smoothing; arithmetic mean of eight active inputs",
                    outcome_fitting="no retention data enter the basin fit or the selection index")
    (OUT / "filter1_fit_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
