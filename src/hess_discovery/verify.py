"""Numerical regression checks for the deployed scientific framework."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from . import HESSDiscovery, generate_candidates
from .resources import supplementary, data_root, verify_model_resources
from .descriptors import reconstruct_descriptors
from .joint_selection import calculate_joint_selection, rank_candidates

def verify(root=None, inference=False, output=None):
    model = HESSDiscovery.from_pretrained(root)
    first = supplementary(1, root)
    frozen = pd.read_csv(first / "screening/candidate_pool_scores.csv", float_precision="round_trip")
    candidates = generate_candidates()
    rows = []
    def add(name, old, new, tolerance):
        x, y = np.asarray(old), np.asarray(new)
        if x.dtype.kind in "OUS" or y.dtype.kind in "OUS":
            delta = 0.0 if np.array_equal(x, y) else float("inf")
        else:
            delta = float(np.max(np.abs(x.astype(float) - y.astype(float))))
        rows.append({"quantity": name, "original_value": float(x) if x.ndim == 0 else f"array[{x.size}]", "refactored_value": float(y) if y.ndim == 0 and y.dtype.kind not in "OUS" else f"array[{y.size}]", "absolute_difference": delta, "tolerance": tolerance, "status": "PASS" if delta <= tolerance else "FAIL"})
    add("candidate count", 3301, len(candidates), 0)
    add("candidate identities and order", frozen.Composition.to_numpy(), candidates.Composition.to_numpy(), 0)
    actual = model.screen(predictions="frozen")
    add("all Filter-1 support scores", frozen.Basin_score, actual.Basin_score, 1e-8)
    add("all joint-selection indices", frozen.joint_index, actual.joint_index, 2e-12)
    add("all EFA percentiles", frozen.efa_priority, actual.efa_priority, 1e-12)
    from scipy.stats import rankdata
    expected_rank = frozen.groupby("n_metals").joint_index.transform(lambda values: rankdata(-np.round(values.to_numpy(), 8), method="average"))
    add("all joint-index ranks", expected_rank, actual.selection_rank, 0)
    add("reference Filter-1 count", 993, actual.filter1_reference_selected.sum(), 0)
    add("reference joint count", 498, actual.reference_selected.sum(), 0)
    scores = pd.read_csv(first / "screening/frozen_scores_3301.csv", float_precision="round_trip")
    add("matched-budget overlap", 201, (actual.reference_selected.to_numpy(bool) & scores.reference_EFA_lexicographic_selected.to_numpy(bool)).sum(), 0)
    # Independent source reconstruction retains the unresolved MSI issue explicitly.
    lookup = reconstruct_descriptors(candidates.Composition, root).set_index("Composition")
    deposited = model.calculate_descriptors(candidates).set_index("Composition")
    msi = "Metastable Segregation Index"
    seven = [c for c in lookup.columns if c != msi]
    add("seven source-reconstructed descriptors", deposited[seven], lookup[seven], 1e-8)
    mismatch = ~np.isclose(lookup[msi], deposited[msi], rtol=0, atol=1e-8)
    add("preserved known MSI mismatch count (not MSI agreement)", 71, mismatch.sum(), 0)
    # Original baseline controls remain explicit and independent of the API inputs.
    control = pd.read_csv(first / "screening/frozen_scores_3301.csv", float_precision="round_trip")
    add("matched-budget EFA indices", control.EFA_matched_budget_index, actual.efa_matched_frequency, 2e-12)
    add("own-threshold EFA frequencies", control.EFA_threshold_frequency, actual.efa_threshold_frequency, 1e-12)
    if inference:
        values = model.predict_efa(candidates)
        add("deployed EFA inference", frozen.Predicted_EFA, values, 5e-4)
        inferred = candidates.assign(Basin_score=actual.Basin_score, Predicted_EFA=values)
        ranked = calculate_joint_selection(inferred)
        add("joint indices under current CPU inference", frozen.joint_index, ranked.joint_index, 1e-12)
    result = pd.DataFrame(rows)
    if output:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False)
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--inference", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--research", action="store_true", help="Also run archived scientific checks, retaining known failures")
    a = p.parse_args()
    try:
        result = verify(a.data_root, a.inference, a.output)
    except FileNotFoundError as error:
        raise SystemExit("BLOCKED_BY_MISSING_DATA: " + str(error))
    except ImportError as error:
        raise SystemExit("BLOCKED_BY_DEPENDENCY: " + str(error))
    print(result.to_string(index=False))
    failed = result.status.eq("FAIL").any()
    if a.research:
        from .reproduce import run
        import subprocess
        for name in ["reference", "pretrained", "descriptors", "candidate_pools", "selection_budgets", "multicriteria", "uncertainty", "processing", "atomistic", "reported_values"]:
            try:
                run(name, a.data_root)
                print(name, "PASS")
            except FileNotFoundError as error:
                failed = True
                print(name, "BLOCKED_BY_MISSING_DATA", error)
            except subprocess.CalledProcessError as error:
                failed = True
                print(name, "FAIL", error.returncode)
    if failed:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
