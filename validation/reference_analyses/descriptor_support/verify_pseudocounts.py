"""Recompute Filter-1 pseudocount sensitivity from the fixed GMM responsibilities."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, rankdata

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
REFERENCE = HERE.parent / "filter1_support_sensitivity/pseudocount"


def evidence_operator(data, responsibilities, features):
    terms = []
    for key in features:
        bins = pd.qcut(data[key], q=20, duplicates="drop", labels=False).to_numpy(int)
        levels = np.unique(bins)
        means = np.array([responsibilities[bins == level].mean(axis=0) for level in levels])
        smooth = pd.DataFrame(means).rolling(3, center=True, min_periods=1).mean().to_numpy()
        terms.append(smooth[np.searchsorted(levels, bins)])
    return np.mean(terms, axis=0)


def main():
    data = pd.read_csv(INPUT / "descriptor_inputs.csv", float_precision="round_trip")
    features = [x["feature_key"] for x in json.loads((INPUT / "descriptor_schema.json").read_text())]
    with np.load(INPUT / "gmm_responsibilities.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["compositions"], data.Composition)
        r = stored["responsibilities"]
    evidence = evidence_operator(data, r, features)
    single, multi = r[data.Exp_Phase == 1].sum(axis=0), r[data.Exp_Phase == 0].sum(axis=0)
    def scores(alpha):
        return np.round(evidence @ ((single + alpha) / (single + multi + 2 * alpha)), 8)

    base = scores(1)
    ranks = pd.read_csv(REFERENCE / "pseudocount_rank_stability.csv", float_precision="round_trip")
    cases = pd.read_csv(REFERENCE / "experimental_candidate_alpha_sensitivity.csv", float_precision="round_trip")
    selected = pd.read_csv(REFERENCE / "pseudocount_selected_set_stability.csv", float_precision="round_trip")
    pairs = pd.read_csv(REFERENCE / "matched_pair_alpha_sensitivity.csv", float_precision="round_trip")
    ids = pd.Index(data.Composition)
    order = data.n_metals.to_numpy(int)
    def fractions(values):
        q = np.empty(len(values))
        for n in np.unique(order):
            use = order == n
            q[use] = (rankdata(-values[use], method="average") - 0.5) / use.sum()
        return q
    q0 = fractions(base)
    for alpha, reference in ranks.groupby("alpha"):
        values = scores(alpha)
        q = fractions(values)
        observed = cases[cases.alpha == alpha].set_index("candidate")
        ix = ids.get_indexer(observed.Composition)
        assert (ix >= 0).all()
        np.testing.assert_allclose(values[ix], observed.B, rtol=0, atol=1e-8)
        np.testing.assert_allclose(q[ix], observed.q_B, rtol=0, atol=1e-12)
        for row in pairs[pairs.alpha == alpha].itertuples():
            a, b = ids.get_indexer(observed.loc[[row.candidate_A, row.candidate_B], "Composition"])
            np.testing.assert_allclose(values[a] - values[b], row.delta_B, atol=1e-12, rtol=0)
        for row in reference.itertuples():
            use = np.ones(len(values), bool) if row.group == "All" else order == int(row.group[3:])
            actual = [spearmanr(base[use], values[use]).statistic, kendalltau(base[use], values[use]).statistic]
            np.testing.assert_allclose(actual, [row.spearman_rho_vs_alpha1, row.kendall_tau_vs_alpha1], atol=1e-12, rtol=0)
        for row in selected[selected.alpha == alpha].itertuples():
            use = np.ones(len(q), bool) if row.group == "All" else order == int(row.group[3:])
            before, after = q0[use] <= row.rho, q[use] <= row.rho
            assert after.sum() == row.number_retained
            jaccard = (before & after).sum() / (before | after).sum()
            np.testing.assert_allclose(jaccard, row.jaccard_vs_alpha1, atol=1e-12, rtol=0)
    print(f"Verified {ranks.alpha.nunique()} pseudocounts and {len(selected)} selected-set comparisons.")


if __name__ == "__main__":
    main()
