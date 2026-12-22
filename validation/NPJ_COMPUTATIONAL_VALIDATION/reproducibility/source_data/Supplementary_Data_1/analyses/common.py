"""Shared ranking functions and paths for the analyses in this folder.

midrank, grid_frequency and target_frequency are the functions used to compute
the deposited joint-selection scores. Scores are rounded to eight decimals
before ranking; ties receive average ranks.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSES = Path(__file__).resolve().parent
ROOT = ANALYSES.parent
SCREENING = ROOT / 'screening'
CUTS = np.linspace(.05, .50, 40)
F0 = .075625
EXPECTED_ORDER_SIZES = {5: 792, 6: 924, 7: 792, 8: 495, 9: 220, 10: 66, 11: 12}


def midrank(values):
    """Midrank fraction (rank - 0.5) / N, with rank 1 for the highest value."""
    return (pd.Series(np.round(np.asarray(values), 8)).rank(
        ascending=False, method="average").to_numpy() - 0.5) / len(values)


def grid_frequency(frame):
    """Joint-selection index and Filter-1 inclusion frequency for one cation order."""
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


def target_frequency(basin, efa, target_index):
    """Joint-selection index for a single candidate (same estimator as grid_frequency)."""
    qb = midrank(basin)
    efa = np.round(efa, 8)
    target_value = efa[target_index]
    count = 0
    for rho in CUTS:
        if qb[target_index] > rho:
            continue
        values = efa[qb <= rho]
        qe = (np.sum(values > target_value) + .5 * np.sum(values == target_value)) / len(values)
        count += int(np.sum(qe <= CUTS))
    return (count / 1600 - F0) / (1 - F0)


def read_pool():
    """Stored scores for all 3,301 candidates."""
    pool = pd.read_csv(SCREENING / 'candidate_pool_scores.csv', float_precision='round_trip')
    assert pool.groupby('n_metals').size().to_dict() == EXPECTED_ORDER_SIZES
    assert len(pool) == 3301 and pool.Composition.is_unique
    assert pool[['Basin_score', 'Predicted_EFA']].notna().all().all()
    return pool
