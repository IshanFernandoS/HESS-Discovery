"""Ranking and joint-selection functions used for the 3,301-candidate screen.

These are the functions that produced the deposited scores. Scores are rounded
to eight decimals before ranking; ties receive average ranks.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CUTS = np.linspace(0.05, 0.50, 40)  # retained-fraction cutoffs for both filters
F0 = 0.075625                       # mean of alpha * eta over the grid


def qr(values):
    """Midrank fraction, (rank - 0.5) / N, with rank 1 for the highest value."""
    return (rankdata(-np.round(np.asarray(values), 8), method="average") - 0.5) / len(values)


def rho(x, y):
    """Spearman correlation with average ranks; NaN if either input is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def reconstruct(pool, budgets_path=None):
    """Recompute the joint index and the two EFA-only controls for every candidate.

    pool needs columns n_metals, Basin_score, Predicted_EFA, joint_index
    and efa_priority. Adds sequential_reconstructed, efa_matched_frequency and
    efa_threshold_frequency. At an EFA boundary tie the matched-budget control
    uses the inclusion probability under random tie breaking, which keeps the
    selected count equal to the joint screen's count.
    """
    budgets = []
    for order, g in pool.groupby("n_metals"):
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
            for eta, count in zip(CUTS, counts):
                budgets.append(dict(n_metals=int(order), rho=float(cut), eta=float(eta),
                                    selected_count=int(count), pool_size=n))
        seq_norm = (seq - F0) / (1 - F0)
        np.testing.assert_allclose(seq_norm, g.joint_index, rtol=0, atol=2e-12)
        np.testing.assert_allclose(1 - qe, g.efa_priority, rtol=0, atol=1e-12)
        pool.loc[g.index, "efa_threshold_frequency"] = (qe[:, None] <= CUTS[None, :]).mean(axis=1)
        pool.loc[g.index, "efa_matched_frequency"] = (efa_budget - F0) / (1 - F0)
        pool.loc[g.index, "sequential_reconstructed"] = seq_norm
    if budgets_path is not None:
        pd.DataFrame(budgets).to_csv(Path(budgets_path), index=False)
    return pool
