"""Original conditional ranking, integrated selection and matched-budget controls."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
CUTS = np.linspace(0.05, 0.50, 40)
F0 = 0.075625

def qr(values):
    """Descending midpoint quantile after the original eight-decimal rounding."""
    return (rankdata(-np.round(np.asarray(values), 8), method="average") - 0.5) / len(values)

def calculate_joint_selection(pool):
    """Compute priorities from n_metals, Basin_score and Predicted_EFA alone.

    No expected indices or expected ranks are required. Each order is ranked
    separately against the supplied pool; changing competitors changes priorities.
    """
    required = {"n_metals", "Basin_score", "Predicted_EFA"}
    missing = required - set(pool.columns)
    if missing:
        raise ValueError("Missing screening inputs: " + ", ".join(sorted(missing)))
    if not pool.n_metals.isin(range(5, 12)).all() or not np.isfinite(pool[["Basin_score", "Predicted_EFA"]].to_numpy(float)).all():
        raise ValueError("Use cation orders five through eleven and finite support/EFA inputs.")
    result = pool.copy().reset_index(drop=True)
    for order, g in result.groupby("n_metals"):
        n = len(g)
        qb, qe = qr(g.Basin_score), qr(g.Predicted_EFA)
        seq, efa_budget = np.zeros(n), np.zeros(n)
        vals = np.round(g.Predicted_EFA.to_numpy(), 8)
        above = rankdata(-vals, method="min") - 1
        ties = rankdata(-vals, method="max") - above
        for cut in CUTS:
            keep = qb <= cut
            counts = np.zeros(len(CUTS), dtype=int)
            if keep.any():
                selected = qr(vals[keep])[:, None] <= CUTS[None, :]
                seq[keep] += selected.sum(axis=1) / 1600
                counts = selected.sum(axis=0)
            probabilities = np.clip((counts[None, :] - above[:, None]) / ties[:, None], 0, 1)
            np.testing.assert_allclose(probabilities.sum(axis=0), counts, atol=1e-10)
            efa_budget += probabilities.sum(axis=1) / 1600
        result.loc[g.index, "joint_frequency"] = seq
        result.loc[g.index, "joint_index"] = (seq - F0) / (1 - F0)
        result.loc[g.index, "efa_priority"] = 1 - qe
        result.loc[g.index, "basin_priority"] = 1 - qb
        result.loc[g.index, "efa_threshold_frequency"] = (qe[:, None] <= CUTS[None, :]).mean(axis=1)
        result.loc[g.index, "efa_matched_frequency"] = (efa_budget - F0) / (1 - F0)
        keep = qb <= 0.30
        reference = np.zeros(n, dtype=bool)
        reference[keep] = qr(vals[keep]) <= 0.50 if keep.any() else False
        result.loc[g.index, "filter1_reference_selected"] = keep
        result.loc[g.index, "reference_selected"] = reference
    return result

def rank_candidates(pool):
    """Average descending ranks within cation order, retaining row order."""
    result = pool.copy()
    result["selection_rank"] = result.groupby("n_metals").joint_index.transform(
        lambda values: rankdata(-np.round(values.to_numpy(), 8), method="average"))
    return result
