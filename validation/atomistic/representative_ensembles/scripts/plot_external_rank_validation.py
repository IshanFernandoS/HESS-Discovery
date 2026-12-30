"""External-rank comparison figure (Fig. S15): GNN EFA ranks versus MACE-MP and CHGNet.

Panel A: Spearman agreement with POCC-DFT EFA for 22 HEC6 compositions.
Panel B: within-order agreement of the GNN with MACE-MP, CHGNet and their
mean-rank consensus for the HEC7-HEC11 sets.
Panel C: midrank favourability percentiles, 1 - (rank - 0.5)/N, for the
matched HEC9 Sc/Y and HEC10 Re+Sc/Re+Y compositions.
All plotted values are recalculated from row-level data and checked against
the stored tables.

Usage: python foundation_efa_validation/representative_ensembles/scripts/plot_external_rank_validation.py
Output: foundation_efa_validation/representative_ensembles/figures/
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "foundation_efa_validation" / "representative_ensembles"
FIG = BASE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ORDER_TABLE = BASE / "tables" / "order_specific_metrics.csv"
PAIRS = BASE / "tables" / "matched_pair_results.csv"
EXT = BASE / "data" / "external_efa.csv"
H6_MET_TABLE = BASE / "hec6_representative_benchmark" / "tables" / "hec6_representative_metrics_by_N.csv"
H6_ACT_TABLE = BASE / "hec6_representative_benchmark" / "tables" / "hec6_representative_vs_regenerated_pocc.csv"
H6_REP = BASE / "hec6_representative_benchmark" / "data" / "hec6_representative_efa.csv"
H6_DEPLOYED = ROOT / "hec6_gnn_reference" / "hec6_nested_leave_one_out_predictions.csv"
H6_PERFORMANCE = ROOT / "hec6_gnn_reference" / "hec6_nested_performance_summary.csv"
H6_MACE_ACT = ROOT / "foundation_efa_validation" / "data" / "hec6_mace_efa_vs_dft.csv"
H6_CHG_ACT = ROOT / "foundation_efa_validation" / "data" / "hec6_chgnet_efa_vs_dft.csv"

COLORS = {
    "GNN": "#3B528B",
    "MACE": "#2A9D8F",
    "CHGNet": "#E76F51",
    "Consensus": "#6A3D9A",
}
MARKERS = {"GNN": "o", "MACE": "s", "CHGNet": "^", "Consensus": "D"}
TOL = 1e-12


def _spearman(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float:
    return float(spearmanr(np.asarray(x, float), np.asarray(y, float)).statistic)


def midrank_favourability(rank: pd.Series | np.ndarray, n: int) -> np.ndarray:
    """Return centred within-set percentile; higher predicted EFA is better."""
    return 1.0 - (np.asarray(rank, float) - 0.5) / float(n)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_unique_compositions(frame: pd.DataFrame, expected_n: int, label: str) -> None:
    key_column = "composition" if "composition" in frame.columns else "_composition_key"
    unique_n = frame[key_column].nunique()
    if len(frame) != expected_n or unique_n != expected_n:
        raise RuntimeError(
            f"{label}: expected {expected_n} one-to-one compositions; "
            f"found {len(frame)} rows and {unique_n} unique compositions"
        )


def canonical_composition(value: str) -> str:
    """Element-set key, independent of element order in the label."""
    match = re.fullmatch(r"\(([^)]+)\)C(\d+)", str(value).strip())
    if not match:
        raise ValueError(f"Cannot parse composition label: {value}")
    elements = re.findall(r"[A-Z][a-z]?", match.group(1))
    return "+".join(sorted(elements)) + f"|C{match.group(2)}"


def derive_hec6_benchmark() -> tuple[dict[str, float], pd.DataFrame]:
    """Recalculate all Panel-A values from the row-level data."""
    deployed = pd.read_csv(H6_DEPLOYED)
    if not np.allclose(deployed["nested_predicted_EFA"], deployed["deployed_prediction"], rtol=0, atol=TOL):
        raise RuntimeError("Nested and deployed HEC6 predictions are not identical in all 22 folds")
    if deployed["selected_checkpoint_id"].nunique() != 1 or not bool(
        (deployed["selected_checkpoint_id"] == deployed["deployed_checkpoint_id"]).all()
    ):
        raise RuntimeError("Not all leave-one-HEC6-out folds selected the deployed checkpoint")
    ref = deployed[["held_out_composition", "reference_EFA", "deployed_prediction"]].rename(
        columns={
            "held_out_composition": "composition",
            "reference_EFA": "POCC_DFT_EFA",
            "deployed_prediction": "GNN_EFA",
        }
    )
    mace = pd.read_csv(H6_MACE_ACT)[["composition", "DFT_EFA", "MACE_EFA"]]
    chg = pd.read_csv(H6_CHG_ACT)[["composition", "DFT_EFA", "CHGNET_EFA"]]
    records = pd.read_csv(H6_REP)
    records = records[records.N.eq(200) & records.lattice_parameter_A.eq(4.5)]
    rep = records.pivot(index="composition", columns="model", values="EFA_rep").reset_index()
    rep = rep.rename(columns={"MACE": "MACE_rep_EFA", "CHGNet": "CHGNet_rep_EFA"})
    references = pd.read_csv(H6_MACE_ACT)[["composition", "DFT_EFA"]].rename(columns={"DFT_EFA": "POCC_DFT_EFA"})
    rep = rep.merge(references, on="composition", validate="one_to_one")
    for frame in [ref, mace, chg, rep]:
        frame["_composition_key"] = frame["composition"].map(canonical_composition)
        if frame["_composition_key"].nunique() != len(frame):
            raise RuntimeError("Canonical composition matching created a duplicate chemistry")
    for frame, label in [
        (ref, "HEC6 deployed-checkpoint reference"),
        (mace, "HEC6 regenerated-POCC MACE"),
        (chg, "HEC6 regenerated-POCC CHGNet"),
        (rep, "HEC6 representative B1"),
    ]:
        _assert_unique_compositions(frame, 22, label)

    actual = ref[["_composition_key", "POCC_DFT_EFA"]].merge(
        mace[["_composition_key", "DFT_EFA", "MACE_EFA"]],
        on="_composition_key", how="inner", validate="one_to_one"
    ).merge(
        chg[["_composition_key", "DFT_EFA", "CHGNET_EFA"]],
        on="_composition_key", how="inner", validate="one_to_one"
    )
    _assert_unique_compositions(actual, 22, "merged regenerated-POCC benchmark")
    if not np.allclose(actual["POCC_DFT_EFA"], actual["DFT_EFA_x"], rtol=0, atol=TOL):
        raise RuntimeError("MACE regenerated-POCC DFT references do not match the HEC6 reference table")
    if not np.allclose(actual["POCC_DFT_EFA"], actual["DFT_EFA_y"], rtol=0, atol=TOL):
        raise RuntimeError("CHGNet regenerated-POCC DFT references do not match the HEC6 reference table")

    rep = ref[["_composition_key", "POCC_DFT_EFA", "GNN_EFA"]].merge(
        rep[["_composition_key", "POCC_DFT_EFA", "MACE_rep_EFA", "CHGNet_rep_EFA"]],
        on="_composition_key",
        how="inner",
        suffixes=("_reference", "_representative"),
        validate="one_to_one",
    )
    _assert_unique_compositions(rep, 22, "merged representative-B1 benchmark")
    if not np.allclose(
        rep["POCC_DFT_EFA_reference"], rep["POCC_DFT_EFA_representative"], rtol=0, atol=TOL
    ):
        raise RuntimeError("Representative-B1 DFT references do not match the HEC6 reference table")

    dft = rep["POCC_DFT_EFA_reference"]
    mace_rank = rep["MACE_rep_EFA"].rank(method="average", ascending=False)
    chg_rank = rep["CHGNet_rep_EFA"].rank(method="average", ascending=False)
    dft_rank = dft.rank(method="average", ascending=False)
    consensus_rank = (mace_rank + chg_rank) / 2.0
    values = {
        "MACE_actual": _spearman(actual["POCC_DFT_EFA"], actual["MACE_EFA"]),
        "MACE_rep": _spearman(dft, rep["MACE_rep_EFA"]),
        "CHGNet_actual": _spearman(actual["POCC_DFT_EFA"], actual["CHGNET_EFA"]),
        "CHGNet_rep": _spearman(dft, rep["CHGNet_rep_EFA"]),
        "GNN": _spearman(dft, rep["GNN_EFA"]),
        "Consensus": _spearman(-dft_rank, -consensus_rank),
    }

    stored_actual = pd.read_csv(H6_ACT_TABLE)
    stored_metrics = pd.read_csv(H6_MET_TABLE)
    deployed_performance = pd.read_csv(H6_PERFORMANCE)
    actual_row = stored_actual.loc[stored_actual["Method"].str.startswith("Regenerated HEC6")].iloc[0]
    rep_row = stored_actual.loc[stored_actual["Method"].eq("representative B1 ensemble, N=200")].iloc[0]
    stored = {
        "MACE_actual": float(actual_row["MACE Spearman"]),
        "MACE_rep": float(rep_row["MACE Spearman"]),
        "CHGNet_actual": float(actual_row["CHGNet Spearman"]),
        "CHGNet_rep": float(rep_row["CHGNet Spearman"]),
        "GNN": float(
            deployed_performance.loc[
                deployed_performance["analysis"].eq("deployed_full22_selection_set"), "spearman_rho"
            ].iloc[0]
        ),
        "Consensus": float(
            stored_metrics.loc[
                stored_metrics["N"].eq(200)
                & stored_metrics["model"].eq("external_consensus_rank"),
                "spearman",
            ].iloc[0]
        ),
    }
    checks = []
    for metric, derived in values.items():
        difference = derived - stored[metric]
        checks.append(
            {
                "panel": "A",
                "metric": metric,
                "derived_value": derived,
                "stored_value": stored[metric],
                "difference": difference,
                "verified": abs(difference) <= TOL,
            }
        )
    return values, pd.DataFrame(checks)


def derive_order_metrics(ext: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recalculate Panel-B correlations from the row-level export."""
    rows = []
    expected_sizes = {7: 10, 8: 10, 9: 10, 10: 8, 11: 12}
    for order_n, group in ext.groupby("cation_order", sort=True):
        n = len(group)
        _assert_unique_compositions(group, expected_sizes[int(order_n)], f"HEC{order_n} external set")
        gnn_rank = group["GNN_EFA"].rank(method="average", ascending=False)
        mace_rank = group["MACE_EFA"].rank(method="average", ascending=False)
        chg_rank = group["CHGNet_EFA"].rank(method="average", ascending=False)
        consensus_rank = (mace_rank + chg_rank) / 2.0
        rows.append(
            {
                "cation_order": f"HEC{int(order_n)}",
                "n": n,
                "MACE_spearman": _spearman(-gnn_rank, -mace_rank),
                "CHGNet_spearman": _spearman(-gnn_rank, -chg_rank),
                "consensus_spearman": _spearman(-gnn_rank, -consensus_rank),
            }
        )
    derived = pd.DataFrame(rows)
    stored = pd.read_csv(ORDER_TABLE)[
        ["cation_order", "n", "MACE_spearman", "CHGNet_spearman", "consensus_spearman"]
    ]
    merged = derived.merge(
        stored, on=["cation_order", "n"], suffixes=("_derived", "_stored"), validate="one_to_one"
    )
    checks = []
    for _, row in merged.iterrows():
        for metric in ["MACE_spearman", "CHGNet_spearman", "consensus_spearman"]:
            difference = float(row[f"{metric}_derived"] - row[f"{metric}_stored"])
            checks.append(
                {
                    "panel": "B",
                    "metric": f"{row['cation_order']} {metric}",
                    "derived_value": row[f"{metric}_derived"],
                    "stored_value": row[f"{metric}_stored"],
                    "difference": difference,
                    "verified": abs(difference) <= TOL,
                }
            )
    return derived, pd.DataFrame(checks)


def derive_panel_c(ext: pd.DataFrame) -> pd.DataFrame:
    """Common-set ranks and centred midrank percentiles."""
    focus = {
        "HEC9 Sc": "(HfMoNbScTaTiVWZr)C9",
        "HEC9 Y": "(HfMoNbTaTiVWYZr)C9",
        "HEC10 Re+Sc": "(HfMoNbReScTaTiVWZr)C10",
        "HEC10 Re+Y": "(HfMoNbReTaTiVWYZr)C10",
    }
    enriched = ext.copy()
    for _, group in enriched.groupby("cation_order"):
        indices = group.index
        n = len(group)
        for model, score_col in [("GNN", "GNN_EFA"), ("MACE", "MACE_EFA"), ("CHGNet", "CHGNet_EFA")]:
            ranks = group[score_col].rank(method="average", ascending=False)
            enriched.loc[indices, f"{model}_rank_verified"] = ranks.to_numpy()
            enriched.loc[indices, f"{model}_percentile_verified"] = midrank_favourability(ranks, n)

    rows = []
    for label, composition in focus.items():
        match = enriched.loc[enriched["composition"].eq(composition)]
        if len(match) != 1:
            raise RuntimeError(f"Panel C composition match is not one-to-one: {composition}")
        row = match.iloc[0]
        n = int((enriched["cation_order"] == row["cation_order"]).sum())
        for model, score_col in [("GNN", "GNN_EFA"), ("MACE", "MACE_EFA"), ("CHGNet", "CHGNet_EFA")]:
            stored_rank = float(row[f"{model}_rank"])
            derived_rank = float(row[f"{model}_rank_verified"])
            if abs(stored_rank - derived_rank) > TOL:
                raise RuntimeError(f"{label} {model}: stored and recalculated ranks differ")
            rows.append(
                {
                    "label": label,
                    "composition": composition,
                    "cation_order": int(row["cation_order"]),
                    "model": model,
                    "raw_EFA": float(row[score_col]),
                    "descending_average_rank": derived_rank,
                    "set_n": n,
                    "midrank_favourability_percentile": float(row[f"{model}_percentile_verified"]),
                    "percentile_convention": "1-(descending_average_rank-0.5)/N",
                    "evaluation_set": "common prespecified order-specific set",
                }
            )
    panel_c = pd.DataFrame(rows)

    pair_rows = pd.read_csv(PAIRS).set_index("pair")
    for pair, a, b in [
        ("HEC9 Sc vs Y", "HEC9 Sc", "HEC9 Y"),
        ("HEC10 Re+Sc vs Re+Y", "HEC10 Re+Sc", "HEC10 Re+Y"),
    ]:
        for model in ["GNN", "MACE", "CHGNet"]:
            pa = float(
                panel_c.loc[
                    panel_c["label"].eq(a) & panel_c["model"].eq(model),
                    "midrank_favourability_percentile",
                ].iloc[0]
            )
            pb = float(
                panel_c.loc[
                    panel_c["label"].eq(b) & panel_c["model"].eq(model),
                    "midrank_favourability_percentile",
                ].iloc[0]
            )
            direction = "A>B" if pa > pb else "B>A" if pa < pb else "tie"
            if direction != pair_rows.loc[pair, f"{model}_direction"]:
                raise RuntimeError(f"{pair} {model}: Panel-C direction does not match matched-pair results")
    return panel_c


def load_verified() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float], pd.DataFrame]:
    ext = pd.read_csv(EXT)
    numeric = [
        "cation_order", "GNN_EFA", "MACE_EFA", "CHGNet_EFA",
        "GNN_rank", "MACE_rank", "CHGNet_rank",
    ]
    for column in numeric:
        ext[column] = pd.to_numeric(ext[column], errors="raise")
    benchmark, check_a = derive_hec6_benchmark()
    order, check_b = derive_order_metrics(ext)
    panel_c = derive_panel_c(ext)
    verification = pd.concat([check_a, check_b], ignore_index=True)
    if not bool(verification["verified"].all()):
        bad = verification.loc[~verification["verified"]]
        raise RuntimeError("Stored values failed verification:\n" + bad.to_string(index=False))
    return order, panel_c, benchmark, verification


def build_source_data(order: pd.DataFrame, panel_c: pd.DataFrame, benchmark: dict[str, float]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model in ["MACE", "CHGNet"]:
        for method, key in [
            ("Regenerated POCC configurations", f"{model}_actual"),
            ("Representative B1 ensemble (N=200)", f"{model}_rep"),
        ]:
            rows.append(
                {"panel": "A", "series": model, "item": method, "value": benchmark[key],
                 "statistic": "Spearman rho", "evaluation_n": 22}
            )
    for model in ["GNN", "Consensus"]:
        rows.append(
            {"panel": "A", "series": model, "item": "HEC6 benchmark", "value": benchmark[model],
             "statistic": "Spearman rho", "evaluation_n": 22}
        )
    for _, row in order.iterrows():
        for series, column in [
            ("GNN-MACE", "MACE_spearman"),
            ("GNN-CHGNet", "CHGNet_spearman"),
            ("GNN-external consensus", "consensus_spearman"),
        ]:
            rows.append(
                {"panel": "B", "series": series, "item": row["cation_order"], "value": row[column],
                 "statistic": "Spearman rho", "evaluation_n": int(row["n"])}
            )
    for _, row in panel_c.iterrows():
        rows.append(
            {
                "panel": "C", "series": row["model"], "item": row["label"],
                "value": row["midrank_favourability_percentile"],
                "statistic": "midrank favourability percentile", "evaluation_n": row["set_n"],
                "composition": row["composition"], "raw_EFA": row["raw_EFA"],
                "descending_average_rank": row["descending_average_rank"],
                "percentile_convention": row["percentile_convention"],
                "evaluation_set": row["evaluation_set"],
            }
        )
    return pd.DataFrame(rows)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "axes.linewidth": 0.72,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def plot(order: pd.DataFrame, panel_c: pd.DataFrame, benchmark: dict[str, float]) -> None:
    configure_style()
    fig = plt.figure(figsize=(7.10, 3.35), facecolor="white")
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.02, 1.33, 1.18], wspace=0.42,
        left=0.085, right=0.992, bottom=0.205, top=0.86,
    )
    axa, axb, axc = [fig.add_subplot(gs[0, index]) for index in range(3)]
    for axis, letter in [(axa, "A"), (axb, "B"), (axc, "C")]:
        axis.text(-0.16, 1.055, letter, transform=axis.transAxes, fontsize=11,
                  fontweight="bold", ha="left", va="bottom")

    # A: actual-configuration and representative-B1 HEC6 benchmarks.
    for model, y in {"MACE": 1.0, "CHGNet": 0.0}.items():
        actual = benchmark[f"{model}_actual"]
        representative = benchmark[f"{model}_rep"]
        axa.plot([actual, representative], [y, y], color="#858585", lw=0.85, zorder=1)
        axa.scatter(actual, y, s=42, marker=MARKERS[model], facecolor="white",
                    edgecolor=COLORS[model], lw=1.1, zorder=3)
        axa.scatter(representative, y, s=42, marker=MARKERS[model], facecolor=COLORS[model],
                    edgecolor="white", lw=0.35, zorder=3)
        axa.text(actual, y + 0.18, f"{actual:.3f}", ha="center", va="bottom", fontsize=6.5, color="#444444")
        axa.text(representative, y - 0.18, f"{representative:.3f}", ha="center", va="top", fontsize=6.5, color="#444444")
    axa.text(
        0.04, 0.035,
        f"Deployed GNN: $\\rho$={benchmark['GNN']:.3f}\nExternal consensus: $\\rho$={benchmark['Consensus']:.3f}",
        transform=axa.transAxes, fontsize=5.9, color="#444444", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=.22", fc="white", ec="#d0d0d0", lw=0.45, alpha=0.94),
    )
    axa.set(xlim=(0.50, 0.90), ylim=(-1.12, 1.40), xlabel="Spearman rank correlation\nwith HEC6 POCC-DFT EFA")
    axa.set_yticks([0, 1], ["CHGNet", "MACE-MP"])
    axa.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    axa.grid(axis="x", color="#e7e7e7", lw=0.42)
    axa.text(0.02, 1.055, "HEC6 ranking benchmark (n=22)", transform=axa.transAxes,
             fontsize=7.0, fontweight="bold", ha="left")
    axa.text(0.02, 0.955, "Regenerated POCC  ○    Representative B1  ●", transform=axa.transAxes,
             fontsize=5.7, color="#555555", ha="left")

    # B: model-wise and consensus rank agreement on each complete prespecified set.
    ordered = order.assign(
        order_number=order["cation_order"].str.replace("HEC", "", regex=False).astype(int)
    ).sort_values("order_number")
    xs = ordered["order_number"].to_numpy()
    axb.axvspan(8.5, 10.5, color="#f1f1f1", zorder=0)
    series = [
        ("GNN-MACE", "MACE_spearman", "MACE", 0.9, 4.2, 0.72),
        ("GNN-CHGNet", "CHGNet_spearman", "CHGNet", 0.9, 4.2, 0.72),
        ("GNN-consensus", "consensus_spearman", "Consensus", 1.65, 5.7, 1.0),
    ]
    for _, column, key, linewidth, markersize, alpha in series:
        axb.plot(xs, ordered[column], marker=MARKERS[key], color=COLORS[key], lw=linewidth,
                 ms=markersize, alpha=alpha, mec="white", mew=0.35, zorder=3)
    axb.axhline(benchmark["Consensus"], color=COLORS["Consensus"], ls="--", lw=0.8, alpha=0.80, zorder=1)
    axb.text(7.02, benchmark["Consensus"] + 0.025,
             f"HEC6 external consensus, $\\rho$={benchmark['Consensus']:.3f}",
             color=COLORS["Consensus"], fontsize=6.2, ha="left", va="bottom",
             bbox=dict(boxstyle="round,pad=.14", fc="white", ec="none", alpha=0.86))
    axb.text(9.5, 0.035, "Experimental\norders", transform=axb.get_xaxis_transform(),
             ha="center", va="bottom", fontsize=6.1, color="#555555")
    axb.set(xlim=(6.7, 11.85), ylim=(0, 1), xlabel="Cation order", ylabel="Spearman rank correlation, $\\rho$")
    axb.set_xticks(xs, [f"{r.cation_order}\n(n={int(r.n)})" for r in ordered.itertuples(index=False)])
    axb.set_yticks(np.arange(0, 1.01, 0.2))
    axb.grid(axis="y", color="#e7e7e7", lw=0.42)
    last = ordered.iloc[-1]
    for label, column, key, _, _, _ in series:
        axb.text(10.90, float(last[column]), label, color=COLORS[key], fontsize=5.7,
                 ha="right", va="center")

    # C: matched pairs on the same prespecified set for every model.
    axc.axis("off")
    axc.text(-0.16, 1.055, "C", transform=axc.transAxes, fontsize=11,
             fontweight="bold", ha="left", va="bottom")
    top = axc.inset_axes([0.0, 0.53, 1.0, 0.39])
    bottom = axc.inset_axes([0.0, 0.08, 1.0, 0.39])
    point_x = np.arange(3)
    pair_specs = [
        (top, "HEC9 (n=10)", "HEC9 Sc", "HEC9 Y", "Sc", "Y"),
        (bottom, "HEC10 (n=8)", "HEC10 Re+Sc", "HEC10 Re+Y", "Re+Sc", "Re+Y"),
    ]
    chemistry_colors = {"Sc": "#277F8E", "Y": "#8A8A8A", "Re+Sc": "#277F8E", "Re+Y": "#8A8A8A"}
    for mini, title, upper_key, lower_key, upper_label, lower_label in pair_specs:
        mini.set_xlim(-0.70, 2.20)
        mini.set_ylim(0.20, 1.02)
        mini.set_xticks(point_x, ["GNN", "MACE-MP", "CHGNet"])
        mini.set_yticks([0.25, 0.50, 0.75, 1.00])
        mini.grid(axis="y", color="#e7e7e7", lw=0.42)
        mini.text(1.0, 0.985, title, transform=mini.transData, ha="center", va="bottom",
                  fontsize=7.0, fontweight="bold", color="#333333")
        mini.spines["top"].set_visible(False)
        mini.spines["right"].set_visible(False)
        if mini is top:
            mini.tick_params(axis="x", labelbottom=False)
            mini.spines["bottom"].set_visible(False)
        for key, short_label in [(upper_key, upper_label), (lower_key, lower_label)]:
            subset = panel_c.loc[panel_c["label"].eq(key)].set_index("model")
            values = np.array(
                [subset.loc[model, "midrank_favourability_percentile"] for model in ["GNN", "MACE", "CHGNet"]],
                float,
            )
            color = chemistry_colors[short_label]
            mini.plot(point_x, values, color=color, lw=1.0, alpha=0.90, zorder=1)
            mini.scatter(point_x, values, s=27, color=[COLORS["GNN"], COLORS["MACE"], COLORS["CHGNet"]],
                         edgecolor="white", lw=0.35, zorder=3)
            mini.text(-0.60, values[0], short_label, ha="left", va="center", fontsize=6.8,
                      color=color, fontweight="bold" if key == upper_key else "normal")
    fig.text(0.692, 0.56, "Favourability percentile\nwithin prespecified set", rotation=90,
             ha="center", va="center", fontsize=7.7, color="#222222")
    fig.text(0.845, 0.035, "Common-set midranks; absolute EFA scales differ.",
             ha="center", va="bottom", fontsize=5.7, color="#555555")

    for suffix in ["pdf", "svg"]:
        fig.savefig(FIG / f"Fig_S_external_rank_validation.{suffix}", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "Fig_S_external_rank_validation.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)



def write_source_data(
    order: pd.DataFrame,
    panel_c: pd.DataFrame,
    benchmark: dict[str, float],
    verification: pd.DataFrame,
) -> None:
    build_source_data(order, panel_c, benchmark).to_csv(
        FIG / "Fig_S_external_rank_validation_source_data.csv", index=False
    )
    verification.to_csv(FIG / "Fig_S_external_rank_validation_verification.csv", index=False)


def main() -> None:
    order, panel_c, benchmark, verification = load_verified()
    plot(order, panel_c, benchmark)
    write_source_data(order, panel_c, benchmark, verification)
    print("PANEL A")
    print(pd.DataFrame([benchmark]).to_string(index=False))
    print("\nPANEL B")
    print(order.to_string(index=False))
    print("\nPANEL C MIDRANK PERCENTILES")
    print(panel_c[["label", "model", "descending_average_rank", "set_n", "midrank_favourability_percentile"]].to_string(index=False))
    print("\nWrote Fig_S_external_rank_validation PDF/SVG/PNG and source data")


if __name__ == "__main__":
    main()
