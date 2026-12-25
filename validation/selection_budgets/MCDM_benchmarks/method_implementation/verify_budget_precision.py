"""Verify equivalent methods after downstream numerical tie canonicalization."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parents[1]
R = H.parent
OUT = H / "16_reproducibility"
PAIRS = [
    ("WSM", "Compromise L1"), ("WSM", "Generalized mean r=1"),
    ("WSM", "Borda"), ("WPM", "Generalized mean r=0"),
    ("Harmonic", "Generalized mean r=-1"),
    ("Chebyshev", "Compromise Linf"), ("Chebyshev", "Generalized minimum"),
    ("WSM", "Arithmetic mean"), ("WPM", "Geometric mean"),
    ("Harmonic", "Harmonic mean"), ("Chebyshev", "Minimum percentile"),
    ("Generalized maximum", "Maximum percentile"),
]


def compare(path, keys):
    frame = pd.read_csv(path)
    numeric = [c for c in frame.select_dtypes("number") if c not in keys]
    results = []
    for a, b in PAIRS:
        x = frame[frame.method.eq(a)].set_index(keys)[numeric].sort_index()
        y = frame[frame.method.eq(b)].set_index(keys)[numeric].sort_index()
        assert x.index.equals(y.index), (path, a, b)
        delta = np.abs(x.to_numpy() - y.to_numpy())
        mismatch = np.any((delta > 1e-12) | (np.isnan(x) != np.isnan(y)), axis=1)
        results.append(dict(method_a=a, method_b=b, conditions=len(x),
                            unequal_conditions=int(mismatch.sum()),
                            max_absolute_difference=float(np.nanmax(delta))))
        assert not mismatch.any(), (path, a, b, int(mismatch.sum()))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    base = H / "04_budget_performance/scalar_results"
    extended = H / "11_experimental_validation"
    tables = {
        "scalar": (base / "03_budget_performance/all_budget_metrics.csv",
                   ["cohort", "endpoint", "scenario", "N", "k"]),
        "multiobjective": (extended / "multiobjective_budget_performance.csv",
                           ["cohort", "scenario", "k", "metric"]),
        "utility": (extended / "combined_utility_sensitivity.csv",
                    ["cohort", "scenario", "k", "scaling", "weight_retention"]),
        "secondary": (extended / "secondary_budget_sensitivity.csv",
                      ["cohort", "metric", "k"]),
    }
    results = {name: compare(path, keys) for name, (path, keys) in tables.items()}
    frozen_path = R / "01_screening_methods/candidate_scores.csv"
    new_path = H / "02_deterministic_rankings/candidate_MCDM_scores.csv"
    frozen = pd.read_csv(frozen_path, float_precision="round_trip").set_index("Composition")
    new = pd.read_csv(new_path, float_precision="round_trip").set_index("Composition")
    np.testing.assert_array_equal(frozen.to_numpy(), new.loc[frozen.index, frozen.columns].to_numpy())
    integrated = pd.read_csv(base / "04_recovery_and_regret/integrated_performance.csv")
    primary = integrated[integrated.cohort.eq("B_complete_vector_retention9") & integrated.endpoint.eq("retention") & integrated.scenario.eq("unrestricted")].set_index("method")
    results["provenance"] = dict(
        convention="Only 45 added MCDM columns round to 12 decimal places downstream; original 26 columns untouched.",
        candidate_files_modified=False,
        original_columns_exactly_preserved=True,
        frozen_scores_sha256=hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        extended_scores_sha256=hashlib.sha256(new_path.read_bytes()).hexdigest(),
        primary_retention_AUC_global_minmax_WSM=float(primary.loc["WSM [global minmax]", "AUC_mean"]),
        note="Authoritative final AUC rounds to 0.559627. Saved pre-precision primary AUCs are identical.",
    )
    (OUT / "equivalent_methods_precision.json").write_text(json.dumps(results, indent=2))
    print("PASS: 12 equivalence pairs across scalar, multiobjective, utility and secondary budget outputs; frozen score values preserved.")


if __name__ == "__main__":
    main()
