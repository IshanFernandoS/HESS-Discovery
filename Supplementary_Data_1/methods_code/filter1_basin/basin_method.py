# Record of the code used for this step. It imports modules from the original
# project workspace (e.g. validations.*) that are not part of this deposit, so it
# does not run here. Use the verification scripts for reproduction.
"""Filter-1 helper functions: descriptor table, Gaussian-mixture fitting and evidence binning.

Imported by fit_8input_basin.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from validations import common

IMPLEMENTATION_VERSION = "v1"
DEFAULT_OUTPUT = Path("validation_outputs/equation_1_5_v1")
NUMERICAL_DECIMALS = 8
AXES = {
    "norm_afe": ("Average Formation Enthalpy", -1),
    "norm_fg": ("Formation Gap", -1),
    "norm_rmis": ("Radius Mismatch", -1),
    "norm_xmis": ("Electronegativity Mismatch", -1),
    "norm_ca": ("Carbon Affinity", -1),
    "norm_mp": ("Minimum Carbide Melting Point", 1),
    "norm_vec": ("Average Valence Count", 1),
    "norm_cfdi": ("Carbide Formation Deviation Index", -1),
    "norm_msi": ("Metastable Segregation Index", 1),
}


def normalize_descriptors(raw):
    out = raw.copy()
    record = []
    for axis, (column, direction) in AXES.items():
        if column not in raw:
            raise ValueError(f"Raw descriptor required to verify normalization: {column}")
        x = pd.to_numeric(raw[column], errors="raise").to_numpy(dtype=np.float64)
        if np.isinf(x).any() or not np.isfinite(x).any():
            raise ValueError(f"Invalid raw descriptor: {column}")
        oriented = direction * x
        lower, upper = float(np.nanmin(oriented)), float(np.nanmax(oriented))
        values = (oriented-lower)/(upper-lower) if upper > lower else np.where(np.isnan(x), np.nan, 0.)
        old = pd.to_numeric(raw[axis], errors="coerce").to_numpy(float) if axis in raw else np.full(len(x), np.nan)
        paired = np.isfinite(old) & np.isfinite(values)
        record.append(dict(axis=axis, raw_column=column, direction=direction,
            oriented_min=lower, oriented_max=upper, raw_unique=int(pd.Series(x).nunique()),
            supplied_unique=int(pd.Series(old).nunique()), normalized_unique=int(pd.Series(values).nunique()),
            max_abs_change=float(np.max(np.abs(old[paired]-values[paired]))) if paired.any() else None,
            missing_rows=int(np.isnan(x).sum())))
        out[axis] = values
    return out, pd.DataFrame(record)


def load_descriptor_table(path=common.DEFAULT_DESCRIPTOR_PATH):
    data, record = normalize_descriptors(common.read_table(path))
    out = common.attach_literature_labels(data)
    if out.Composition.duplicated().any():
        raise ValueError("Duplicate canonical candidate compositions")
    out.attrs["normalization_record"] = record.to_dict("records")
    out.attrs["implementation_version"] = IMPLEMENTATION_VERSION
    return out


def descriptor_feature_columns(df, include_cfdi=True, exclude=None):
    excluded = {str(x).lower() for x in (exclude or [])}
    wanted = [axis for axis in AXES if (include_cfdi or axis != "norm_cfdi") and axis.lower() not in excluded]
    if any(axis not in df for axis in wanted):
        raise ValueError("Incomplete normalized descriptor matrix")
    return wanted


def _component_mapping(responsibilities, labels, mask, calibrate):
    r = np.asarray(responsibilities, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    y = np.asarray(labels)[mask].astype(float)
    if not np.isfinite(r).all() or (r < 0).any() or not np.allclose(r.sum(axis=1), 1):
        raise ValueError("Invalid GMM responsibilities")
    if len(y) < 2 or set(np.unique(y)) != {0., 1.}:
        raise ValueError("Both single- and multiphase labels are required; no unsupervised phase fallback")
    single_mass = np.round(r[mask][y == 1].sum(axis=0), NUMERICAL_DECIMALS)
    multi_mass = np.round(r[mask][y == 0].sum(axis=0), NUMERICAL_DECIMALS)
    component_is_single = single_mass >= multi_mass
    raw = np.round(r[:, component_is_single].sum(axis=1), NUMERICAL_DECIMALS)
    iso = None
    values = raw.copy()
    if calibrate and len(y) >= 25:
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw[mask], y)
        values = iso.predict(raw)
    values = np.round(values, NUMERICAL_DECIMALS)
    record = pd.DataFrame(dict(component=np.arange(r.shape[1]), single_mass=single_mass,
        multi_mass=multi_mass, label_mass=single_mass+multi_mass,
        component_is_single=component_is_single, tied_mass=single_mass == multi_mass,
        zero_label_mass=(single_mass+multi_mass) == 0))
    return values, component_is_single, iso, record


def map_components_to_scores(responsibilities, y_labels, is_labeled, calibrate=True):
    values, mapping, _, _ = _component_mapping(responsibilities, y_labels, is_labeled, calibrate)
    return values, mapping


@dataclass
class GMMResult(common.GMMResult):
    calibrator: object = None
    component_diagnostics: object = None
    search_results: object = None


def fit_gmm_posterior(df, feature_cols, seed=42, k_values=None,
                      covariance_types=("full", "tied", "diag", "spherical"), calibrate=True):
    if not feature_cols or not set(feature_cols).issubset(AXES):
        raise ValueError("Only the defined descriptor axes may enter the GMM")
    x = df[list(feature_cols)].apply(pd.to_numeric, errors="raise")
    good = np.isfinite(x.to_numpy(float)).all(axis=1)
    complete = df.loc[good].copy().reset_index(drop=True)
    if len(complete) < 5:
        raise ValueError("Too few complete descriptor rows")
    scaler = StandardScaler().fit(x.loc[good].to_numpy(float))
    scaled = scaler.transform(x.loc[good].to_numpy(float))
    best, records = None, []
    ks = list(k_values) if k_values is not None else list(range(2, 30))
    with threadpool_limits(limits=1):
        for k in ks:
            if k >= len(complete):
                continue
            for covariance in covariance_types:
                try:
                    model = GaussianMixture(n_components=int(k), covariance_type=covariance,
                        tol=1e-4, reg_covar=1e-6, max_iter=500, n_init=5,
                        init_params="kmeans", random_state=seed).fit(scaled)
                    bic = float(model.bic(scaled))
                    records.append(dict(k=k, covariance_type=covariance, bic=bic,
                        converged=bool(model.converged_), iterations=int(model.n_iter_), error=""))
                    if model.converged_ and np.isfinite(bic) and (best is None or bic < best["bic"]):
                        best = dict(model=model, bic=bic, k=int(k), covariance_type=covariance)
                except (ValueError, np.linalg.LinAlgError) as error:
                    records.append(dict(k=k, covariance_type=covariance, bic=np.nan,
                        converged=False, iterations=0, error=str(error)))
            if len(ks) > 1:
                print(f"GMM {k}/{max(ks)}; best BIC={best['bic'] if best else None}", flush=True)
        if best is None:
            raise RuntimeError("No converged finite-BIC GMM")
        model = best.pop("model")
        responsibilities = model.predict_proba(scaled)
    values, mapping, iso, diagnostic = _component_mapping(responsibilities,
        complete.Exp_Phase.to_numpy(), complete.Exp_Phase.isin([0, 1]).to_numpy(), calibrate)
    complete["gmm_comp"] = responsibilities.argmax(axis=1)
    complete["P_single"] = values
    complete["sample_phase_label"] = np.where(values >= .5, "Single-like", "Multi-like")
    complete["component_phase_label"] = np.where(mapping[complete.gmm_comp], "Single-like", "Multi-like")
    return GMMResult(complete, list(feature_cols), scaler, model, responsibilities, scaled,
        mapping, best, iso, diagnostic, pd.DataFrame(records))


def compute_equation_basin_scores(df_x, feature_cols, n_bins_per_feature=20, roll_smooth=3):
    if n_bins_per_feature < 1 or roll_smooth < 0:
        raise ValueError("Invalid bin/smoothing parameters")
    p = pd.to_numeric(df_x["P_single"], errors="raise").to_numpy(float)
    if np.isinf(p).any() or ((p[np.isfinite(p)] < 0) | (p[np.isfinite(p)] > 1)).any():
        raise ValueError("Invalid mapped posterior")
    scores = df_x[["Composition", "n_metals", "P_single"]].copy()
    bands = []
    for feature in feature_cols:
        x = pd.to_numeric(df_x[feature], errors="raise").to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(p)
        evidence_all = np.full(len(x), np.nan)
        scores[f"evidence__{feature}"] = evidence_all
        if ok.sum() < 3:
            continue
        v = x[ok]
        if np.ptp(v) == 0:
            edges = np.array([v[0], v[0]])
            ids = np.zeros(len(v), dtype=int)
        else:
            ids, edges = pd.qcut(v, q=n_bins_per_feature, duplicates="drop", labels=False, retbins=True)
            ids = np.asarray(ids, dtype=int)
        occupied = np.unique(ids)
        means = np.array([p[ok][ids == i].mean() for i in occupied])
        mapped = means.copy()
        if roll_smooth > 1:
            mapped = pd.Series(means).rolling(roll_smooth, center=True, min_periods=1).mean().to_numpy()
        evidence_all[ok] = mapped[np.searchsorted(occupied, ids)]
        scores[f"evidence__{feature}"] = evidence_all
        for j, i in enumerate(occupied):
            bands.append(dict(feature=feature, bin_id=int(i), bin_left=float(edges[i]),
                bin_right=float(edges[i+1]), include_left=bool(i == 0),
                bin_mid=float(v[ids == i].mean()), count=int((ids == i).sum()),
                mean_posterior=float(means[j]), evidence=float(mapped[j])))
    columns = [f"evidence__{f}" for f in feature_cols]
    scores["n_evidence"] = scores[columns].notna().sum(axis=1)
    scores["Basin_score"] = scores[columns].mean(axis=1).round(NUMERICAL_DECIMALS)
    if not bands:
        raise ValueError("No descriptor evidence bands")
    return scores, pd.DataFrame(bands)


def apply_equation_selection(basin_scores, efa_predictions, rho, eta, orders=(9, 10, 11), efa_column="Predicted_EFA"):
    basin = basin_scores.copy()
    if basin.Composition.astype(str).map(common.canonicalize).duplicated().any():
        raise ValueError("Duplicate candidate composition")
    for column in ("Basin_score", "P_single"):
        values = pd.to_numeric(basin[column], errors="raise")
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite selection score: {column}")
        basin[column] = values.round(NUMERICAL_DECIMALS)
    efa = efa_predictions.copy()
    efa[efa_column] = pd.to_numeric(efa[efa_column], errors="raise")
    if not np.isfinite(efa[efa_column]).all():
        raise ValueError("Nonfinite EFA prediction")
    selected_comps = set(basin.loc[basin.n_metals.isin(orders), "Composition"].map(common.canonicalize))
    if not selected_comps.issubset(set(efa.Composition.map(common.canonicalize))):
        raise ValueError("EFA predictions must cover the complete requested candidate pools")
    return common.apply_equation_selection(basin, efa, rho, eta, orders, efa_column)
