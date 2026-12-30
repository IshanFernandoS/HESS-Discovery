"""Plot the filter-comparison figure (Fig. S16): phase AUROC, selected counts and examples.

Panel A uses the apparent phase AUROC values for the 45 phase-labelled records
(phase_metrics.csv). Panel B counts candidates selected at the reference cut
(alpha = 0.30, eta = 0.50). Panel C shows phase-labelled compositions with high
predicted EFA that Filter 1 rejects, and supported compositions with lower EFA.

Usage: python analyses/filter_ablation/plot_filter_ablation.py
Output: reproduced_figures/figS16_filter_ablation.{pdf,png,svg}
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POOL = ROOT / "screening/candidate_pool_scores.csv"
BASIN = ROOT / "release_artifacts/basin_inputs.csv"
METRICS = HERE / "phase_metrics.csv"
OUT = ROOT / "reproduced_figures"
COLS = {"Filter 1 only": "basin_priority", "EFA only": "efa_priority",
        "Sequential": "joint_index"}
PAL = {"Filter 1 only": "#440154", "EFA only": "#21918c", "Sequential": "#fde725"}


def inputs():
    pool = pd.read_csv(POOL)
    phase = pd.read_csv(BASIN).dropna(subset=["Exp_Phase"])[["Composition", "n_metals", "Exp_Phase"]]
    phase = phase.merge(pool.drop(columns=["n_metals"]), on="Composition", validate="one_to_one")
    metrics = pd.read_csv(METRICS)
    examples = []
    for label, mask, ascending in [
        ("High EFA rejected by Filter 1", ~phase.passes_basin, False),
        ("Filter-1-supported lower EFA", phase.passes_basin, True),
    ]:
        part = phase.loc[mask].sort_values(["n_metals", "Predicted_EFA"], ascending=[True, ascending]).head(4)
        for _, row in part.iterrows():
            examples.append({"example": label, "Composition": row.Composition,
                             "Predicted_EFA": float(row.Predicted_EFA)})
    return pool, metrics, pd.DataFrame(examples)


def make_figure(pool, phase_df, examples_df):
    sns.set_theme(style="ticks", context="paper", font="DejaVu Sans", font_scale=.82)
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": .6})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [1.15, 1.1, 1.25]})
    fig.subplots_adjust(left=.08, right=.995, bottom=.23, top=.88, wspace=.48)
    for axis, rectangle in zip(ax, [(.08, .23, .21, .65),
                                    (.38, .23, .17, .65),
                                    (.75, .23, .245, .65)]):
        axis.set_position(rectangle)
    auc = phase_df[phase_df.metric.eq("AUROC")].copy()
    sns.barplot(data=auc, x="method", y="value", order=list(COLS), palette=PAL,
                errorbar=None, ax=ax[0], width=.65)
    ax[0].set(xlabel="", ylabel="Phase AUROC", ylim=(0, 1.02))
    ax[0].set_xticklabels(["Filter 1", "EFA", "Sequential"], rotation=35, ha="right")
    ax[0].text(.02, 1.02, "apparent 45-record cohort", transform=ax[0].transAxes, fontsize=6.5, va="bottom")
    vals = [int(pool.passes_basin.sum()), int((pool.efa_threshold_frequency >= .3).sum()), int(pool.passes_both.sum())]
    bars = ax[1].bar(range(3), vals, color=[PAL["Filter 1 only"], PAL["EFA only"], PAL["Sequential"]], width=.62)
    ax[1].set(xticks=range(3), xticklabels=["Filter 1", "EFA", "Sequential"], ylabel="Candidates selected", ylim=(0, 1400))
    for bar, value in zip(bars, vals):
        ax[1].text(bar.get_x()+bar.get_width()/2, value+35, str(value), ha="center", fontsize=7)
    ax[1].text(.5, 1.02, "fixed reference cut; n = 3,301", transform=ax[1].transAxes,
               fontsize=6.5, va="bottom", ha="center")
    ax[1].text(.5, -.29, "matched-budget overlap = 201/498", transform=ax[1].transAxes,
               fontsize=6, va="top", ha="center")
    ex = examples_df.copy()
    ex["label"] = ex.example.map({"High EFA rejected by Filter 1": "high EFA, rejected", "Filter-1-supported lower EFA": "supported, lower EFA"})
    y = np.arange(len(ex))[::-1]
    colors = [PAL["Filter 1 only"] if val == "supported, lower EFA" else PAL["EFA only"] for val in ex.label]
    ax[2].scatter(ex.Predicted_EFA, y, c=colors, s=24, zorder=3)
    ax[2].set(yticks=y, yticklabels=[f"{comp}\n{label}" for comp,label in zip(ex.Composition,ex.label)],
              xlabel="Predicted EFA", ylabel="Phase-labelled examples")
    ax[2].tick_params(axis="y", labelsize=5.3)
    ax[2].set_xticks([40,50,60])
    ax[2].legend(handles=[Line2D([],[],marker="o",ls="",color=PAL["EFA only"],label="high EFA, rejected"),
                          Line2D([],[],marker="o",ls="",color=PAL["Filter 1 only"],label="supported, lower EFA")],
                  frameon=False, fontsize=5.8, loc="lower right")
    for i, axis in enumerate(ax):
        axis.text(-.16, 1.07, "ABC"[i], transform=axis.transAxes, fontweight="bold", fontsize=10)
        sns.despine(ax=axis)
    return fig, ax


def main():
    pool, metrics, examples = inputs()
    fig, ax = make_figure(pool, metrics, examples)
    assert [p.get_height() for p in ax[1].patches] == [993, 1231, 498]
    expected = ["(MoNbTaTiW)C5", "(CrMoTiVW)C5", "(HfMoNbTaV)C5", "(HfNbTaVW)C5",
                "(CrHfNbTaZr)C5", "(CrHfTaTiZr)C5", "(HfTaTiWZr)C5", "(CrNbTaTiZr)C5"]
    assert examples.Composition.tolist() == expected
    OUT.mkdir(exist_ok=True)
    for extension in ["pdf", "png", "svg"]:
        fig.savefig(OUT/f"figS16_filter_ablation.{extension}", dpi=600)
    plt.close(fig)
    print("Selected at reference cut (Filter 1, EFA, joint):", [993, 1231, 498])
    print("Wrote", OUT/"figS16_filter_ablation.pdf")


if __name__ == "__main__":
    main()
