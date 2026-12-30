"""Composition-level ranks and indices under candidate deletion at probabilities 0.10-0.80 (Table 2, Table S42).

For each deletion probability, 200 draws remove non-sample candidates
independently while the six samples stay in their cation-order pools. Stored
scores, fitted models and the 40 x 40 grid are fixed; within-order ranks and
joint indices are recomputed. The 0.20 draws reuse the stored masks.

Usage: python analyses/candidate_pool_deletion/scripts/composition_rank_sensitivity.py
Output: analyses/candidate_pool_deletion/reproduced/
"""
from pathlib import Path
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs"
OUTPUT = ROOT / "reproduced"
OUTPUT.mkdir(exist_ok=True)

pool = pd.read_csv(ROOT.parents[1] / "screening/candidate_pool_scores.csv", float_precision="round_trip")
queries_frame = pd.read_csv(
    INPUT / "six_specimen_fullprecision.csv", float_precision="round_trip"
)
assert len(pool) == 3301 and pool["Composition"].is_unique
assert len(queries_frame) == 6

queries = np.array(
    [pool.index[pool["Composition"].eq(c)][0] for c in queries_frame["Composition"]]
)
sample_names = queries_frame["sample"].tolist()
query_orders = queries_frame["n_metals"].astype(int).to_numpy()
order_positions = {
    int(order): group.index.to_numpy()
    for order, group in pool.groupby("n_metals", sort=True)
}

raw_support = np.round(pool["Basin_score"].to_numpy(), 8)
raw_efa = np.round(pool["Predicted_EFA"].to_numpy(), 8)
grid = np.linspace(0.05, 0.50, 40)
f0 = 0.075625
tolerance = 1e-12
deletion_probabilities = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80])
draws_per_setting = 200


def joint_index(order_pool):
    """Return the frozen sequential joint index for one retained order pool."""
    support = raw_support[order_pool]
    efa = raw_efa[order_pool]
    n_candidates = len(order_pool)
    support_fraction = (rankdata(-support, method="average") - 0.5) / n_candidates
    events = np.zeros(n_candidates, dtype=int)
    for alpha in grid:
        retained = np.flatnonzero(support_fraction <= alpha)
        if len(retained):
            conditional = (
                rankdata(-efa[retained], method="average") - 0.5
            ) / len(retained)
            events[retained] += (
                conditional[:, None] <= grid[None, :]
            ).sum(axis=1)
    return (events / 1600.0 - f0) / (1.0 - f0)


def query_indices(mask):
    assert mask[queries].all()
    result = np.empty(6)
    for order in sorted(set(query_orders)):
        retained = order_positions[order][mask[order_positions[order]]]
        values = joint_index(retained)
        lookup = {candidate: index for index, candidate in enumerate(retained)}
        for query in np.flatnonzero(query_orders == order):
            result[query] = values[lookup[queries[query]]]
    return result


def pair_signs(values):
    differences = np.array([values[a] - values[b] for a, b in pairs])
    return np.where(
        np.abs(differences) <= tolerance, 0, np.sign(differences)
    ).astype(int)


def top_two_weights(values):
    rounded = np.round(values, 12)
    cutoff = np.sort(rounded)[::-1][1]
    weights = (rounded > cutoff).astype(float)
    tied = rounded == cutoff
    weights[tied] = (2 - weights.sum()) / tied.sum()
    assert abs(weights.sum() - 2) < tolerance
    return weights


def order_pattern(values):
    rounded = np.round(values, 12)
    levels = sorted(set(rounded), reverse=True)
    return " > ".join(
        " = ".join(
            sample_names[index]
            for index in range(6)
            if rounded[index] == level
        )
        for level in levels
    )


baseline_values = query_indices(np.ones(len(pool), dtype=bool))
np.testing.assert_allclose(
    baseline_values, queries_frame["sequential"].to_numpy(), atol=tolerance, rtol=0
)
baseline_ranks = rankdata(-np.round(baseline_values, 12), method="average")
pairs = list(itertools.combinations(range(6), 2))
baseline_signs = pair_signs(baseline_values)
strict_pairs = baseline_signs != 0
assert strict_pairs.sum() == 14 and (~strict_pairs).sum() == 1
baseline_top_two = top_two_weights(baseline_values)
assert np.array_equal(np.flatnonzero(baseline_top_two), np.array([0, 1]))
baseline_pattern = order_pattern(baseline_values)

baseline_export = queries_frame[["sample", "Composition", "n_metals"]].copy()
baseline_export["joint_index"] = baseline_values
baseline_export["rank_among_six"] = baseline_ranks
baseline_export.sort_values(["rank_among_six", "sample"]).to_csv(
    OUTPUT / "baseline_order.csv", index=False
)

rng = np.random.Generator(np.random.PCG64(0))
uniforms = np.zeros((draws_per_setting, len(pool)))
for _, positions in order_positions.items():
    uniforms[:, positions] = rng.random((draws_per_setting, len(positions)))

stored = np.load(INPUT / "shared_deletion_masks.npz")
assert np.array_equal(uniforms > 0.20, stored["raw_keep"])

draw_rows = []
query_rows = []
pair_rows = []
pool_rows = []
protected_20 = None
for deletion_probability in deletion_probabilities:
    masks = uniforms > deletion_probability
    masks[:, queries] = True
    if np.isclose(deletion_probability, 0.20):
        protected_20 = masks.copy()
    for draw, mask in enumerate(masks):
        values = query_indices(mask)
        ranks = rankdata(-np.round(values, 12), method="average")
        signs = pair_signs(values)
        weights = top_two_weights(values)
        strict_preserved = bool(
            np.all(signs[strict_pairs] == baseline_signs[strict_pairs])
        )
        bottom_tie_changed = bool(np.any((~strict_pairs) & (signs != 0)))
        draw_rows.append(
            {
                "deletion_probability": deletion_probability,
                "draw": draw,
                "exact_full_order_preserved": bool(
                    np.array_equal(signs, baseline_signs)
                ),
                "all_original_strict_relations_preserved": strict_preserved,
                "top_two_set_preserved": bool(
                    np.max(np.abs(weights - baseline_top_two)) < tolerance
                ),
                "strict_pair_reversals": int(
                    np.sum(signs * baseline_signs < 0)
                ),
                "new_ties_among_originally_distinct": int(
                    np.sum(strict_pairs & (signs == 0))
                ),
                "original_bottom_tie_broken": bottom_tie_changed,
                "only_original_bottom_tie_changed": bool(
                    strict_preserved and bottom_tie_changed
                ),
                "spearman_with_baseline": float(
                    spearmanr(baseline_values, values).statistic
                ),
                "kendall_tau_b_with_baseline": float(
                    kendalltau(baseline_values, values).statistic
                ),
                "full_order": order_pattern(values),
            }
        )
        for index, sample in enumerate(sample_names):
            query_rows.append(
                {
                    "deletion_probability": deletion_probability,
                    "draw": draw,
                    "sample": sample,
                    "Composition": queries_frame.iloc[index]["Composition"],
                    "joint_index": values[index],
                    "rank": ranks[index],
                    "baseline_index": baseline_values[index],
                    "baseline_rank": baseline_ranks[index],
                    "exact_baseline_rank": bool(
                        abs(ranks[index] - baseline_ranks[index]) < tolerance
                    ),
                    "top_two_weight": weights[index],
                }
            )
        for pair_index, (a, b) in enumerate(pairs):
            pair_rows.append(
                {
                    "deletion_probability": deletion_probability,
                    "draw": draw,
                    "a": sample_names[a],
                    "b": sample_names[b],
                    "baseline_relation": int(baseline_signs[pair_index]),
                    "perturbed_relation": int(signs[pair_index]),
                    "same_relation": bool(
                        signs[pair_index] == baseline_signs[pair_index]
                    ),
                }
            )
        for order in (9, 10):
            positions = order_positions[order]
            pool_rows.append(
                {
                    "deletion_probability": deletion_probability,
                    "draw": draw,
                    "n_metals": order,
                    "original_pool_size": len(positions),
                    "retained_pool_size": int(mask[positions].sum()),
                    "actual_fraction_removed": float((~mask[positions]).mean()),
                }
            )

assert protected_20 is not None
assert np.array_equal(protected_20, stored["protected_keep"])

draw_frame = pd.DataFrame(draw_rows)
query_frame = pd.DataFrame(query_rows)
pair_frame = pd.DataFrame(pair_rows)
pool_frame = pd.DataFrame(pool_rows)
draw_frame.to_csv(OUTPUT / "all_draw_order_results.csv", index=False)
query_frame.to_csv(OUTPUT / "all_query_scores_and_ranks.csv", index=False)
pair_frame.to_csv(OUTPUT / "all_pair_relations.csv", index=False)
pool_frame.to_csv(OUTPUT / "actual_pool_sizes.csv", index=False)

summary_rows = []
for probability, group in draw_frame.groupby("deletion_probability", sort=True):
    row = {"deletion_probability": probability, "draws": len(group)}
    for name, column in [
        ("exact_order", "exact_full_order_preserved"),
        ("strict_order", "all_original_strict_relations_preserved"),
        ("top_two", "top_two_set_preserved"),
        ("bottom_tie_only_changed", "only_original_bottom_tie_changed"),
    ]:
        row[name + "_draws"] = int(group[column].sum())
        row[name + "_percent"] = 100 * float(group[column].mean())
    row["draws_with_strict_reversal"] = int(
        group["strict_pair_reversals"].gt(0).sum()
    )
    row["draws_with_new_ties"] = int(
        group["new_ties_among_originally_distinct"].gt(0).sum()
    )
    row["median_spearman_with_baseline"] = float(
        group["spearman_with_baseline"].median()
    )
    row["median_kendall_with_baseline"] = float(
        group["kendall_tau_b_with_baseline"].median()
    )
    counts = group["full_order"].value_counts()
    row["most_frequent_order"] = counts.index[0]
    row["most_frequent_order_draws"] = int(counts.iloc[0])
    assert row["strict_order_draws"] == (
        row["exact_order_draws"] + row["bottom_tie_only_changed_draws"]
    )
    summary_rows.append(row)
summary = pd.DataFrame(summary_rows)
summary.to_csv(OUTPUT / "order_preservation_summary.csv", index=False)

composition_rows = []
for (probability, sample), group in query_frame.groupby(
    ["deletion_probability", "sample"], sort=False
):
    row = {
        "deletion_probability": probability,
        "sample": sample,
        "baseline_rank": float(group["baseline_rank"].iloc[0]),
        "mean_rank": float(group["rank"].mean()),
        "median_rank": float(group["rank"].median()),
        "rank_min": float(group["rank"].min()),
        "rank_q05": float(group["rank"].quantile(0.05)),
        "rank_q95": float(group["rank"].quantile(0.95)),
        "rank_max": float(group["rank"].max()),
        "exact_baseline_rank_percent": 100
        * float(group["exact_baseline_rank"].mean()),
        "mean_top_two_weight": float(group["top_two_weight"].mean()),
        "baseline_index": float(group["baseline_index"].iloc[0]),
    }
    quantiles = group["joint_index"].quantile([0, 0.05, 0.5, 0.95, 1])
    for key, value in zip(
        ["index_min", "index_q05", "index_median", "index_q95", "index_max"],
        quantiles,
    ):
        row[key] = float(value)
    composition_rows.append(row)
composition = pd.DataFrame(composition_rows)
composition.to_csv(OUTPUT / "composition_rank_and_index_summary.csv", index=False)

display_order = [sample_names[index] for index in [0, 1, 3, 5, 2, 4]]
composition.pivot(
    index="deletion_probability", columns="sample", values="mean_rank"
)[display_order].to_csv(OUTPUT / "mean_rank_by_deletion.csv")
composition.pivot(
    index="deletion_probability", columns="sample", values="index_median"
)[display_order].to_csv(OUTPUT / "median_index_by_deletion.csv")

frequencies = (
    draw_frame.groupby(["deletion_probability", "full_order"], sort=False)
    .size()
    .rename("draws")
    .reset_index()
)
frequencies["percent"] = frequencies["draws"] / draws_per_setting * 100
frequencies.sort_values(
    ["deletion_probability", "draws"], ascending=[True, False]
).to_csv(OUTPUT / "all_order_patterns_and_frequencies.csv", index=False)

pair_summary = (
    pair_frame.groupby(["deletion_probability", "a", "b", "baseline_relation"])
    .agg(
        draws=("draw", "size"),
        preserved=("same_relation", "sum"),
        a_above_b=("perturbed_relation", lambda values: int(values.eq(1).sum())),
        tied=("perturbed_relation", lambda values: int(values.eq(0).sum())),
        a_below_b=("perturbed_relation", lambda values: int(values.eq(-1).sum())),
    )
    .reset_index()
)
pair_summary["preserved_percent"] = (
    pair_summary["preserved"] / pair_summary["draws"] * 100
)
pair_summary.to_csv(OUTPUT / "pairwise_order_preservation.csv", index=False)

pool_summary = (
    pool_frame.groupby(["deletion_probability", "n_metals"])
    .agg(
        remaining_min=("retained_pool_size", "min"),
        remaining_median=("retained_pool_size", "median"),
        remaining_max=("retained_pool_size", "max"),
        actual_deletion_mean=("actual_fraction_removed", "mean"),
    )
    .reset_index()
)
pool_summary.to_csv(OUTPUT / "pool_size_summary.csv", index=False)

expected = {
    0.10: (105, 200),
    0.20: (77, 200),
    0.30: (64, 199),
    0.40: (49, 191),
    0.50: (47, 193),
    0.60: (21, 186),
    0.70: (17, 185),
    0.80: (8, 180),
}
for probability, (exact, top_two) in expected.items():
    row = summary[np.isclose(summary["deletion_probability"], probability)].iloc[0]
    assert row["exact_order_draws"] == exact
    assert row["top_two_draws"] == top_two
assert len(draw_frame) == 1600 and len(query_frame) == 9600
assert np.allclose(
    query_frame.groupby(["deletion_probability", "draw"])["rank"].sum(), 21
)

verification = {
    "passed": True,
    "candidate_universe": 3301,
    "protected_queries": 6,
    "deletion_probabilities": deletion_probabilities.tolist(),
    "draws_per_setting": draws_per_setting,
    "total_draws": len(draw_frame),
    "query_score_rows": len(query_frame),
    "random_generator": "PCG64",
    "seed": 0,
    "stored_20pct_raw_masks_identical": True,
    "stored_20pct_protected_masks_identical": True,
    "baseline_order": baseline_pattern,
    "baseline_strict_pair_relations": int(strict_pairs.sum()),
    "baseline_tied_pairs": int((~strict_pairs).sum()),
}
print(json.dumps(verification, indent=2))

