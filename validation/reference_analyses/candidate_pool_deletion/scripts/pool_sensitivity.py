"""Candidate-pool deletion at probability 0.20 with all six samples kept (Fig. S13, Section S25).

Uses the 200 stored deletion masks (inputs/shared_deletion_masks.npz; PCG64,
seed 0, drawn order by order). In each draw the six samples stay in their
cation-order pools and every other candidate is kept or removed according to
the mask. The joint index and the within-order EFA percentile are recomputed
in the reduced pools, and their six-sample Spearman correlations with r_min
are compared. The script first checks the full-pool scores and the
one-sample-at-a-time draws (single_sample_deletion_draws.csv).

Usage: python analyses/candidate_pool_deletion/scripts/pool_sensitivity.py
Output: analyses/candidate_pool_deletion/reproduced/pool_*.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from common import grid_frequency, midrank, read_pool, target_frequency  # noqa: E402
from rank_sensitivity import MODES, load_cohort, paired_metrics  # noqa: E402

CONFIG = {'n_draws': 200, 'masks_file': 'inputs/shared_deletion_masks.npz', 'delta_tie_tolerance': 1e-12,
          'empirical_delta_quantiles': [0, 0.025, 0.05, 0.5, 0.95, 0.975, 1]}


def main():
    output = ROOT / "reproduced"
    output.mkdir(exist_ok=True)
    config = CONFIG
    pool = read_pool()
    cohort = load_cohort(ROOT / "inputs/six_specimen_fullprecision.csv")
    composition_lookup = {c: i for i, c in enumerate(pool.Composition)}
    queries = np.array([composition_lookup[r["Composition"]] for r in cohort])
    values = np.array([float(r["r_min"]) for r in cohort])
    nb = np.array([r["near_background_Y"] == "true" for r in cohort])
    masks = np.load(ROOT / config["masks_file"])
    raw, protected = masks["raw_keep"], masks["protected_keep"]
    assert np.array_equal(masks["query_positions"], queries)
    assert protected[:, queries].all()

    # Check the full-pool scores before any perturbation.
    baseline = pool[["Composition", "n_metals", "joint_index", "efa_priority"]].copy()
    for order, group in pool.groupby("n_metals", sort=True):
        baseline.loc[group.index, "sequential_recomputed"], _ = grid_frequency(group)
        baseline.loc[group.index, "EFA_percentile_recomputed"] = 1 - midrank(group.Predicted_EFA)
    baseline["sequential_abs_error"] = abs(baseline.sequential_recomputed - baseline.joint_index)
    baseline["EFA_abs_error"] = abs(baseline.EFA_percentile_recomputed - baseline.efa_priority)
    assert baseline.sequential_abs_error.max() <= 1e-12
    assert baseline.EFA_abs_error.max() <= 1e-12
    baseline.to_csv(output / "pool_full_baseline_verification.csv", index=False, float_format="%.17g")

    # Check the stored single-sample deletion draws.
    stored_draws = pd.read_csv(ROOT / "inputs/single_sample_deletion_draws.csv", float_precision="round_trip")
    stored_draws = stored_draws.set_index(["Composition", "draw"])
    reproduction = []
    for row, global_i in zip(cohort, queries):
        order = int(row["n_metals"])
        group_positions = pool.index[pool.n_metals == order].to_numpy()
        local_i = int(np.flatnonzero(group_positions == global_i)[0])
        group = pool.loc[group_positions]
        for draw in range(config["n_draws"]):
            keep = raw[draw, group_positions].copy()
            keep[local_i] = True
            frequency = target_frequency(group.Basin_score.to_numpy()[keep],
                                         group.Predicted_EFA.to_numpy()[keep],
                                         int(keep[:local_i].sum()))
            stored = stored_draws.loc[(row["Composition"], draw)]
            err = abs(frequency - float(stored.frequency))
            assert err <= 1e-12 and int(keep.sum()) == int(stored.pool_size_after)
            reproduction.append({"sample": row["sample"], "draw": draw,
                                 "frequency_reproduced": frequency,
                                 "frequency_stored": float(stored.frequency),
                                 "abs_error": err, "pool_size_after": int(keep.sum())})
    pd.DataFrame(reproduction).to_csv(output / "single_sample_deletion_check.csv", index=False, float_format="%.17g")
    print("Full-pool indices and 1,200 original single-query draws verified.", flush=True)

    score_rows, pool_counts = [], []
    seq = np.empty((config["n_draws"], 6))
    efa = np.empty_like(seq)
    for draw in range(config["n_draws"]):
        for order, group in pool.groupby("n_metals", sort=True):
            group_positions = group.index.to_numpy()
            keep = protected[draw, group_positions]
            g = group.loc[keep].copy()
            assert len(g) > 0
            selection, support_frequency = grid_frequency(g)
            qb = midrank(g.Basin_score)
            qe = midrank(g.Predicted_EFA)
            retained = qb <= .30
            conditional = np.full(len(g), np.nan)
            if retained.any():
                conditional[retained] = midrank(g.loc[retained, "Predicted_EFA"])
            passed = retained & (conditional <= .50)
            pool_counts.append({"draw": draw, "n_metals": int(order), "original_n": len(group),
                                "raw_survivors": int(raw[draw, group_positions].sum()),
                                "protected_pool_n": len(g), "reference_descriptor_survivors": int(retained.sum()),
                                "reference_sequential_selected": int(passed.sum())})
            for j, global_i in enumerate(queries):
                if int(cohort[j]["n_metals"]) != int(order):
                    continue
                local_i = int(np.flatnonzero(g.index.to_numpy() == global_i)[0])
                seq[draw, j] = selection[local_i]
                efa[draw, j] = 1 - qe[local_i]
                # Single-candidate calculation as a cross-check.
                assert abs(target_frequency(g.Basin_score.to_numpy(), g.Predicted_EFA.to_numpy(), local_i) - selection[local_i]) <= 1e-12
                score_rows.append({"draw": draw, "sample": cohort[j]["sample"],
                                   "Composition": cohort[j]["Composition"], "n_metals": int(order),
                                   "r_min_original": values[j], "near_background_Y": bool(nb[j]),
                                   "raw_query_was_kept": bool(raw[draw, global_i]),
                                   "pool_size_after": len(g), "sequential": seq[draw, j],
                                   "selection_frequency": selection[local_i] * (1 - .075625) + .075625,
                                   "descriptor_inclusion_frequency": support_frequency[local_i],
                                   "Filter1_priority": 1 - qb[local_i], "EFA_percentile": efa[draw, j],
                                   "conditional_qE_reference": conditional[local_i],
                                   "passes_descriptor_reference": bool(retained[local_i]),
                                   "passes_both_reference": bool(passed[local_i])})
        if (draw + 1) % 25 == 0:
            print(f"Paired protected pools: {draw + 1}/{config['n_draws']} draws", flush=True)
    assert np.isfinite(seq).all() and np.isfinite(efa).all()
    metrics = []
    for mode in MODES:
        for draw in range(config["n_draws"]):
            metric = paired_metrics(seq[draw], efa[draw], values, nb, mode)
            metric["draw"] = draw
            metrics.append(metric)
    frame = pd.DataFrame(metrics)
    frame.to_csv(output / "pool_draw_correlations.csv", index=False, float_format="%.17g")
    pd.DataFrame(score_rows).to_csv(output / "pool_query_scores.csv", index=False, float_format="%.17g")
    pd.DataFrame(pool_counts).to_csv(output / "pool_counts_by_draw_order.csv", index=False)
    summaries = []
    for mode, subset in frame.groupby("mode", sort=False):
        delta = subset.delta_sequential_minus_EFA.to_numpy()
        tol = config["delta_tie_tolerance"]
        higher, tied, lower = delta > tol, abs(delta) <= tol, delta < -tol
        assert (higher.astype(int) + tied + lower == 1).all()
        summary = {"mode": mode, "n_draws": len(subset), "n_specimens": 6,
                   "delta_tie_tolerance": tol,
                   "sequential_higher_draws": int(higher.sum()), "tied_draws": int(tied.sum()),
                   "EFA_higher_draws": int(lower.sum()),
                   "sequential_higher_fraction": float(higher.mean()), "tied_fraction": float(tied.mean()),
                   "EFA_higher_fraction": float(lower.mean()),
                   "rho_sequential_min": float(subset.rho_sequential.min()),
                   "rho_sequential_max": float(subset.rho_sequential.max()),
                   "rho_EFA_min": float(subset.rho_EFA_percentile.min()),
                   "rho_EFA_max": float(subset.rho_EFA_percentile.max())}
        summary.update({f"delta_q{int(q * 1000):03d}": float(np.quantile(delta, q, method="linear"))
                        for q in config["empirical_delta_quantiles"]})
        summaries.append(summary)
    pd.DataFrame(summaries).to_csv(output / "pool_sensitivity_summary.csv", index=False, float_format="%.17g")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
