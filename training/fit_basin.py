"""Fit the eight-input basin geometry with the original BIC search (optional)."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from hess_discovery.resources import supplementary
ART = supplementary(1) / "release_artifacts"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for fit results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = pd.read_csv(ART / "basin_inputs.csv", float_precision="round_trip")
    features = json.loads((ART / "filter1_fit_settings.json").read_text())["active_features"]
    x = data[features].to_numpy(float)
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    best = None
    records = []
    with threadpool_limits(limits=1):
        for k in range(2, 30):
            for covariance in ("full", "tied", "diag", "spherical"):
                try:
                    model = GaussianMixture(n_components=k, covariance_type=covariance,
                                            tol=1e-4, reg_covar=1e-6, max_iter=500, n_init=5,
                                            init_params="kmeans", random_state=42).fit(scaled)
                    bic = float(model.bic(scaled))
                    records.append((k, covariance, bic, model.converged_, model.n_iter_, ""))
                    if model.converged_ and np.isfinite(bic) and (best is None or bic < best[0]):
                        best = (bic, model)
                except (ValueError, np.linalg.LinAlgError) as error:
                    records.append((k, covariance, np.nan, False, 0, str(error)))
    pd.DataFrame(records, columns=["k", "covariance_type", "bic", "converged", "iterations", "error"]).to_csv(
        args.output / "basin_bic_search.csv", index=False)
    if best is None:
        raise RuntimeError("No mixture converged.")
    joblib.dump({"features": features, "scaler": scaler, "gmm": best[1]}, args.output / "basin_geometry.joblib")
    print(f"Lowest BIC: {best[0]:.8f}, {best[1].n_components} components, {best[1].covariance_type}")


if __name__ == "__main__":
    main()
