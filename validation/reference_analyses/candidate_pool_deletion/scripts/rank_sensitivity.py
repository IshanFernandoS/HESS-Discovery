"""Six-sample retention correlations, sample omission and tied low-Y outcome ranks.

Recomputes the joint-index and EFA-percentile Spearman correlations with r_min
for the six new samples under two outcome conventions: the reported numerical
values, and a common rank for the three low-Y samples (HEC9 Y, HEC10 Sc+Y,
HEC10 Re+Y). Each sample is also omitted in turn. Scores are not changed.

Usage: python analyses/candidate_pool_deletion/scripts/rank_sensitivity.py
Output: analyses/candidate_pool_deletion/reproduced/rank_*.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import pearsonr, rankdata, spearmanr


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
MODES = ("original_numeric", "NB_Y_tied_rank")
NUMERICAL_TIE_TOLERANCE = 1e-12
EXPECTED = {
    "HEC9 Re": "(HfMoNbReTaTiVWZr)C9",
    "HEC9 Sc": "(HfMoNbScTaTiVWZr)C9",
    "HEC9 Y": "(HfMoNbTaTiVWYZr)C9",
    "HEC10 Re+Sc": "(HfMoNbReScTaTiVWZr)C10",
    "HEC10 Sc+Y": "(HfMoNbScTaTiVWYZr)C10",
    "HEC10 Re+Y": "(HfMoNbReTaTiVWYZr)C10",
}
NB_SAMPLES = {"HEC9 Y", "HEC10 Sc+Y", "HEC10 Re+Y"}


def outcome_ranks(r_min, near_background_Y, mode="original_numeric"):
    """Rank supplied outcomes afresh, optionally tying present NB-Y ranks.

    Subset calls recompute ranks in that subset. Numeric outcome values remain
    unchanged. The tied-NB convention assigns their mean original rank to every
    NB-Y observation. In this six-specimen series NB outcomes form the lowest
    outcome block; an unexpected interleaving fails rather than inventing a rule.
    """
    values = np.asarray(r_min, dtype=float)
    nb = np.asarray(near_background_Y, dtype=bool)
    if values.ndim != 1 or nb.shape != values.shape:
        raise ValueError("Outcomes and NB flags must be matching one-dimensional arrays")
    if not np.isfinite(values).all():
        raise ValueError("All supplied numeric outcomes must be finite")
    if mode not in MODES:
        raise ValueError(f"Unknown outcome convention: {mode}")
    ranks = rankdata(values, method="average")
    if mode == "NB_Y_tied_rank" and nb.any():
        if (~nb).any() and ranks[nb].max() >= ranks[~nb].min():
            raise ValueError("NB outcomes no longer form the low-outcome block")
        ranks[nb] = ranks[nb].mean()
    return ranks


def rank_correlation(scores, r_min, near_background_Y, mode="original_numeric"):
    """Tie-aware Spearman correlation, recomputing score/outcome subset ranks."""
    score = np.asarray(scores, dtype=float)
    outcome = outcome_ranks(r_min, near_background_Y, mode)
    if score.ndim != 1 or score.shape != outcome.shape:
        raise ValueError("Scores and outcomes must be matching one-dimensional arrays")
    if not np.isfinite(score).all():
        raise ValueError("All supplied scores must be finite")
    score_rank = rankdata(score, method="average")
    if len(score_rank) < 2 or np.ptp(score_rank) == 0 or np.ptp(outcome) == 0:
        return float("nan")
    return float(pearsonr(score_rank, outcome).statistic)


def paired_metrics(sequence, efa_percentile, r_min, near_background_Y,
                   mode="original_numeric"):
    seq = rank_correlation(sequence, r_min, near_background_Y, mode)
    efa = rank_correlation(efa_percentile, r_min, near_background_Y, mode)
    delta = seq - efa
    winner = ("undefined" if not np.isfinite(delta) else
              "tie" if abs(delta) <= NUMERICAL_TIE_TOLERANCE else
              "sequential" if delta > 0 else "EFA_percentile")
    return {"mode": mode, "n": int(len(r_min)), "rho_sequential": seq,
            "rho_EFA_percentile": efa, "delta_sequential_minus_EFA": delta,
            "higher_descriptive_correlation": winner}


def load_cohort(path):
    """Read the six samples and check their identities and low-Y flags."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 6 or {r["sample"] for r in rows} != set(EXPECTED):
        raise ValueError("Snapshot must contain exactly the six specified specimens")
    if len({r["Composition"] for r in rows}) != 6:
        raise ValueError("Expected six unique nominal compositions")
    for row in rows:
        if row["Composition"] != EXPECTED[row["sample"]]:
            raise ValueError(f"Composition mismatch: {row['sample']}")
        if row["near_background_Y"] not in {"true", "false"}:
            raise ValueError("NB flags must be explicit lowercase true/false")
        if (row["near_background_Y"] == "true") != (row["sample"] in NB_SAMPLES):
            raise ValueError(f"NB flag mismatch: {row['sample']}")
        if int(row["n_metals"]) not in {9, 10}:
            raise ValueError("Only the six HEC9/HEC10 samples are used here")
    return rows


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".17g") if isinstance(v, float) else v
                             for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ANALYSIS_ROOT / "inputs/six_specimen_fullprecision.csv")
    parser.add_argument("--output-dir", type=Path, default=ANALYSIS_ROOT / "reproduced")
    args = parser.parse_args()
    rows = load_cohort(args.input)
    samples = np.array([r["sample"] for r in rows])
    compositions = np.array([r["Composition"] for r in rows])
    seq = np.array([float(r["sequential"]) for r in rows])
    efa = np.array([float(r["EFA_percentile"]) for r in rows])
    values = np.array([float(r["r_min"]) for r in rows])
    nb = np.array([r["near_background_Y"] == "true" for r in rows])
    saved_values = values.copy()
    saved_seq, saved_efa = seq.copy(), efa.copy()

    # Check the reported six-sample values before the sensitivity runs.
    baseline = paired_metrics(seq, efa, values, nb, "original_numeric")
    if (round(baseline["rho_sequential"], 3),
            round(baseline["rho_EFA_percentile"], 3)) != (0.986, 0.943):
        raise AssertionError(f"Published baseline failed: {baseline}")
    if not np.isclose(baseline["rho_sequential"], spearmanr(seq, values).statistic,
                      rtol=0, atol=1e-14):
        raise AssertionError("Rank-Pearson and scipy Spearman disagree")
    floor_indices = [i for i, name in enumerate(samples)
                     if name in {"HEC9 Y", "HEC10 Sc+Y"}]
    if seq[floor_indices[0]] != seq[floor_indices[1]]:
        raise AssertionError("stored sequential-score floor tie was lost")

    baselines, ranks, leave_one, leave_one_ranks = [], [], [], []
    for mode in MODES:
        baselines.append(paired_metrics(seq, efa, values, nb, mode))
        ry = outcome_ranks(values, nb, mode)
        rs, re = rankdata(seq, method="average"), rankdata(efa, method="average")
        for i, row in enumerate(rows):
            ranks.append({"mode": mode, "sample": row["sample"],
                          "Composition": row["Composition"],
                          "r_min_original_numeric_string": row["r_min"],
                          "near_background_Y": bool(nb[i]),
                          "outcome_rank": float(ry[i]),
                          "sequential_score": float(seq[i]),
                          "sequential_rank": float(rs[i]),
                          "EFA_percentile": float(efa[i]),
                          "EFA_percentile_rank": float(re[i])})
        for omitted in range(6):
            keep = np.arange(6) != omitted
            metric = paired_metrics(seq[keep], efa[keep], values[keep], nb[keep], mode)
            metric.update(omitted_sample=str(samples[omitted]),
                          omitted_Composition=str(compositions[omitted]),
                          retained_NB_Y=int(nb[keep].sum()),
                          retained_samples=" | ".join(samples[keep]))
            leave_one.append(metric)
            subset_ranks = [outcome_ranks(values[keep], nb[keep], mode),
                            rankdata(seq[keep], method="average"),
                            rankdata(efa[keep], method="average")]
            for j, i in enumerate(np.flatnonzero(keep)):
                leave_one_ranks.append({"mode": mode,
                                       "omitted_sample": str(samples[omitted]),
                                       "sample": str(samples[i]),
                                       "outcome_rank": float(subset_ranks[0][j]),
                                       "sequential_rank": float(subset_ranks[1][j]),
                                       "EFA_percentile_rank": float(subset_ranks[2][j])})
    assert np.array_equal(saved_values, values)
    assert np.array_equal(saved_seq, seq) and np.array_equal(saved_efa, efa)

    summary_by_mode = {}
    for mode in MODES:
        subset = [r for r in leave_one if r["mode"] == mode]
        summary_by_mode[mode] = {
            "rho_sequential_min_max": [min(r["rho_sequential"] for r in subset),
                                       max(r["rho_sequential"] for r in subset)],
            "rho_EFA_percentile_min_max": [min(r["rho_EFA_percentile"] for r in subset),
                                           max(r["rho_EFA_percentile"] for r in subset)],
            "delta_min_max": [min(r["delta_sequential_minus_EFA"] for r in subset),
                              max(r["delta_sequential_minus_EFA"] for r in subset)],
            "sequential_higher_deletions": [r["omitted_sample"] for r in subset
                                            if r["higher_descriptive_correlation"] == "sequential"],
            "EFA_higher_deletions": [r["omitted_sample"] for r in subset
                                     if r["higher_descriptive_correlation"] == "EFA_percentile"],
            "tied_deletions": [r["omitted_sample"] for r in subset
                               if r["higher_descriptive_correlation"] == "tie"],
        }
    summary = {
        "rank_method": "Pearson correlation of average ranks; subsets re-ranked separately",
        "low_Y_tied_convention": "the three low-Y outcomes share their mean rank; values are not changed",
        "baselines": baselines,
        "leave_one_out_summary": summary_by_mode,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "rank_baselines.csv", baselines)
    write_csv(args.output_dir / "rank_outcome_ranks.csv", ranks)
    write_csv(args.output_dir / "rank_leave_one_out.csv", leave_one)
    write_csv(args.output_dir / "rank_leave_one_out_ranks.csv", leave_one_ranks)
    (args.output_dir / "rank_sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"baselines": baselines, "leave_one_out_summary": summary_by_mode},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
