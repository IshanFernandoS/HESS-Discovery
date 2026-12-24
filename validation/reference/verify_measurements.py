"""Check file integrity and recompute the main reported statistics from the deposited data.

Checks:
  - every file listed in SHA256SUMS.txt is present and unchanged;
  - the 3,301-candidate screen (counts per cation order, index normalization);
  - Fig. 3A Spearman correlations (joint index 0.910, GNN EFA 0.644, Filter-1 B 0.133);
  - Fig. 3B cation profiles (11 complete vectors, 91 cation ratios);
  - Fig. 4A dropout summaries (5,000 passes per matched pair);
  - Fig. 4B Sc ratios and Fig. 4C composition paths and frozen indices;
  - Fig. S13 candidate-pool draw counts;
  - the Table S12 EDS value quoted in the text (Sc in HEC10 Sc+Y, 0.97 of nominal).

Usage: python verify_data.py
"""
from pathlib import Path
import hashlib
import json
import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from screening.joint_selection import qr

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT/name)


def check_checksums():
    n = 0
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.lstrip('*')
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
        n += 1
    return n


def main():
    files = check_checksums()

    p = read('screening/frozen_scores_3301.csv')
    expected = {5: 792, 6: 924, 7: 792, 8: 495, 9: 220, 10: 66, 11: 12}
    assert len(p) == 3301 and p.Composition.nunique() == 3301
    assert p.groupby('n_metals').size().to_dict() == expected
    np.testing.assert_allclose(p.sequential_index, (p.sequential_raw_frequency - .075625)/.924375, atol=1e-12, rtol=0)

    metals = "Cr Hf Mo Nb Re Sc Ta Ti V W Y Zr".split()
    universe = {frozenset(elements) for order in expected for elements in combinations(metals, order)}
    observed = {frozenset(re.findall(r"[A-Z][a-z]?", comp.split(")")[0])) for comp in p.Composition}
    assert observed == universe
    for _, group in p.groupby("n_metals"):
        first = qr(group.B_raw) <= 0.30
        second = np.zeros(len(group), dtype=bool)
        second[first] = qr(group.EFA_raw[first]) <= 0.50
        np.testing.assert_array_equal(first, group.reference_Filter1_selected)
        np.testing.assert_array_equal(second, group.reference_sequential_selected)
    assert p.reference_Filter1_selected.sum() == 993
    assert p.reference_sequential_selected.sum() == p.reference_EFA_lexicographic_selected.sum() == 498
    assert (p.reference_sequential_selected & p.reference_EFA_lexicographic_selected).sum() == 201

    records = read("screening/outputs/retention_per_record_baselines.csv")
    new = records[records.this_work]
    complete = records[records.same_scope_complete_vector_available]
    evenness = records.dropna(subset=["N_eff_over_n"])
    table1 = {}
    for label, group, endpoint, sizes, reference in [
        ("six_retention", new, "r_min", (6, 6), [.886, .943, .986]),
        ("combined_retention", records, "r_min", (12, 11), [.644, .789, .910]),
        ("complete_retention", complete, "r_min", (9, 9), [.867, .795, .895]),
        ("six_evenness", new, "N_eff_over_n", (6, 6), [.771, .886, .899]),
        ("combined_evenness", evenness, "N_eff_over_n", (11, 10), [.469, .831, .927]),
    ]:
        assert (len(group), group.Composition.nunique()) == sizes
        values = [float(spearmanr(group[score], group[endpoint]).statistic)
                  for score in ["Predicted_EFA", "efa_own_threshold_frequency", "sequential_index"]]
        np.testing.assert_allclose(values, reference, atol=0.0005, rtol=0)
        table1[label] = values

    a = read('data/figure3/Figure3A_plotted_data.csv')
    assert len(a) == 12
    columns = ['joint_selection_index_normalized', 'GNN_predicted_EFA_raw_inverse_eV_per_atom', 'filter1_support_B_raw']
    correlations = {c: float(spearmanr(a[c], a.matrix_ratio).statistic) for c in columns}
    np.testing.assert_allclose(list(correlations.values()), [.9100882964109944, .6444843508712786, .1331000289842858], atol=1e-12, rtol=0)

    profiles = read('data/figure3/Figure3B_plotted_cation_profiles.csv')
    assert profiles['sample'].nunique() == 11 and len(profiles) == 91
    np.testing.assert_allclose(profiles.groupby('sample').normalized_cation_fraction.sum(), 1, atol=1e-12, rtol=0)

    passes = read('data/figure4/query_indices_by_pass.csv')
    summary = read('data/figure4/paired_delta_summary.csv')
    assert len(passes) == 5000 and passes.pass_id.nunique() == 5000
    dropout = {}
    for order in ['HEC9', 'HEC10']:
        r = summary.loc[summary.pair == order].iloc[0]
        d = passes['delta_I_' + order].to_numpy()
        np.testing.assert_allclose(np.quantile(d, [.05, .5, .95]),
                                   r[['delta_q05', 'delta_median', 'delta_q95']].to_numpy(float), atol=1e-12, rtol=0)
        counts = [int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())]
        assert counts == [r.positive_count, r.tie_count, r.negative_count]
        dropout[order] = {'positive_tied_negative': counts, 'median': float(np.median(d))}

    draws = read('data/figure4/panelB_draw_level_derived.csv')
    omission = read('data/figure4/panelB_summary_derived.csv')
    assert len(draws) == 1400
    assert omission.condition.is_unique and len(omission) == 7
    for r in omission.itertuples():
        g = draws[draws.condition == r.condition]
        assert len(g) == 200
        assert int((g.delta_rho > 1e-12).sum()) == r.index_higher_draws
        assert int((abs(g.delta_rho) <= 1e-12).sum()) == r.tied_draws
        assert int((g.delta_rho < -1e-12).sum()) == r.EFA_higher_draws
        np.testing.assert_allclose(g.delta_rho, g.rho_index - g.rho_EFA_percentile, atol=1e-12, rtol=0)
    pool = read('analyses/candidate_pool_deletion/outputs/pool_sensitivity_summary.csv')
    assert sorted(pool.sequential_higher_draws.tolist()) == [183, 198]

    eds = read('data/experimental/TableS12_matrix_composition.csv')
    rows = eds.set_index('Specimen').loc[['HEC9 Sc', 'HEC10 Re+Sc', 'HEC10 Sc+Y']]
    np.testing.assert_allclose(rows.Sc_source_ratio, [.54, .20, .97], atol=1e-12, rtol=0)
    assert np.isclose(rows.loc['HEC10 Re+Sc', 'Re_source_ratio'], .64)
    assert rows.loc['HEC10 Sc+Y', 'Y_category'] == 'near_background_Y'

    paths = read('data/figure4/Figure4C_composition_paths.csv').set_index('node_id')
    assert len(paths) == 15 and paths.index.is_unique and paths.composition.is_unique
    ref = p.set_index('Composition').loc[paths.composition]
    np.testing.assert_array_equal(paths.cation_order, ref.n_metals)
    np.testing.assert_allclose(paths.joint_selection_index, ref.sequential_index, atol=1e-12, rtol=0)
    maxima = paths.groupby('cation_order').joint_selection_index.transform('max')
    np.testing.assert_array_equal(paths.highest_index_path, paths.joint_selection_index == maxima)
    metals = {i: set(re.findall(r'[A-Z][a-z]?', row.composition.split(')')[0]))
              for i, row in paths.iterrows()}
    edges = [(parent, child) for child, parents in paths.parent_node_ids.dropna().items()
             for parent in parents.split(';')]
    assert len(set(edges)) == len(edges) == 24
    for parent, child in edges:
        assert metals[parent] < metals[child] and len(metals[child] - metals[parent]) == 1
    assert sum(paths.at[a, 'highest_index_path'] * paths.at[b, 'highest_index_path']
               for a, b in edges) == 6

    print(json.dumps({'passed': True, 'files_checked': files, 'candidate_counts': expected,
                      'table1_raw_frequency_index': table1, 'figure3A_spearman': correlations, 'figure4A_dropout': dropout}, indent=2))


if __name__ == '__main__':
    main()
