"""Reproduce the group-held-out score-to-retention diagnostics in Table S27.

Each fit uses the experimental endpoint in its training groups. The screening
scores supplied as predictors are fixed. Loss is averaged by chemistry within
each held-out group, then equally across groups.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDICTORS = {
    "EFA-only matched budget": ["efa_matched_budget_index"],
    "Order + Y": ["n_metals", "Y_present"],
    "Joint-selection index + order + Y": ["sequential_index", "n_metals", "Y_present"],
    "Joint-selection index": ["sequential_index"],
    "Training mean": [],
}
# Rows follow the predictor order above; columns are the four printed MAEs.
TABLE_S27 = [
    [0.210, 0.191, 0.038, 0.031],
    [0.282, 0.282, 0.078, 0.063],
    [0.143, 0.143, 0.063, 0.058],
    [0.162, 0.162, 0.023, 0.023],
    [0.240, 0.240, 0.045, 0.045],
]


def chemistry_weights(frame):
    return 1.0 / frame.groupby("Composition")["Composition"].transform("size").to_numpy()


def fold_errors(train, test, endpoint, features):
    x = train[features].to_numpy(dtype=float)
    xt = test[features].to_numpy(dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    design = np.column_stack([np.ones(len(train)), (x - mean) / scale])
    held = np.column_stack([np.ones(len(test)), (xt - mean) / scale])
    w = np.sqrt(chemistry_weights(train))
    coefficients = np.linalg.lstsq(design * w[:, None], train[endpoint].to_numpy() * w, rcond=None)[0]
    prediction = held @ coefficients
    observed = test[endpoint].to_numpy()
    return [np.average(abs(p - observed), weights=chemistry_weights(test))
            for p in (prediction, np.clip(prediction, 0, 1))]


def main():
    records = pd.read_csv(ROOT / "screening/outputs/retention_per_record_baselines.csv")
    assert records.groupby("Composition").validation_group.nunique().max() == 1
    results = {}
    for label, features in PREDICTORS.items():
        row = []
        for endpoint, n_groups in (("r_min", 4), ("N_eff_over_n", 3)):
            cohort = records.dropna(subset=[endpoint])
            assert cohort.validation_group.nunique() == n_groups
            folds = [fold_errors(cohort.loc[cohort.validation_group != group], test, endpoint, features)
                     for group, test in cohort.groupby("validation_group")]
            row.extend(np.mean(folds, axis=0))
        results[label] = row
    table = pd.DataFrame.from_dict(results, orient="index", columns=[
        "retention_MAE", "retention_bounded_MAE", "evenness_MAE", "evenness_bounded_MAE"])
    np.testing.assert_array_equal(table.round(3).to_numpy(), TABLE_S27)
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
