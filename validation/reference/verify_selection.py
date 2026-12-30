"""Rebuild the joint-selection index and the EFA-only controls from the stored scores.

For every candidate this recomputes the 40 x 40 threshold grid from the stored
Filter-1 support (B) and GNN-predicted EFA, checks the result against
frozen_scores_3301.csv, and recomputes the retention correlations reported in
the paper (Table 4 and Table S49). Outputs are written to screening/reproduced/.

Usage: python screening/verify_joint_selection.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from joint_selection import CUTS, F0, qr, reconstruct, rho

HERE = Path(__file__).resolve().parent
OUT = HERE / 'reproduced'
FLOOR = -F0 / (1 - F0)
TOL = 1e-12
METHODS = {
    'sequential_index': ('Joint-selection index', 'sequential_raw_frequency', 'normalized index; F0 = 0.075625'),
    'efa_matched_budget_index': ('EFA-only matched-budget index', 'efa_matched_budget_raw_frequency', 'normalized index; F0 = 0.075625'),
    'efa_own_threshold_frequency': ('EFA-only own-threshold frequency', 'efa_own_threshold_frequency', 'raw frequency over 40 EFA cutoffs')}
NEW_ORDER = ['HEC9 Re', 'HEC9 Sc', 'HEC9 Y', 'HEC10 Re+Sc', 'HEC10 Re+Y', 'HEC10 Sc+Y']
LIT_ORDER = ['Wang20 no Cr', 'Wang20 CrMo', 'Wang20 CrW', 'Kong25', 'Su23', 'Wang22']


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def budget_arrays(pool):
    """Save every selection mask and the integer terms needed for EFA tie weights."""
    n = len(pool)
    orders = np.array(sorted(pool.n_metals.unique()), dtype=int)
    seq = np.zeros((n, 1600), dtype=bool)
    keep_all = np.zeros((n, 40), dtype=bool)
    own = np.zeros((n, 40), dtype=bool)
    conditional = np.full((n, 40), np.nan)
    qb_all = np.zeros(n); qe_all = np.zeros(n)
    above_all = np.zeros(n, dtype=np.int16); tie_all = np.zeros(n, dtype=np.int16)
    counts_all = np.zeros((len(orders), 40, 40), dtype=np.int16)
    matched = np.zeros(n); records = []
    max_budget_error = 0.
    for oi, order in enumerate(orders):
        rows = np.flatnonzero(pool.n_metals.to_numpy() == order)
        g = pool.iloc[rows]
        qb, qe = qr(g.Basin_score), qr(g.Predicted_EFA)
        qb_all[rows] = qb; qe_all[rows] = qe
        vals = np.round(g.Predicted_EFA.to_numpy(), 8)
        above = rankdata(-vals, method='min') - 1
        ties = rankdata(-vals, method='max') - above
        above_all[rows] = above.astype(np.int16); tie_all[rows] = ties.astype(np.int16)
        own[rows] = qe[:, None] <= CUTS[None, :]
        for ri, cut in enumerate(CUTS):
            keep = qb <= cut; keep_all[rows, ri] = keep
            counts = np.zeros(40, dtype=int)
            if keep.any():
                q_cond = qr(vals[keep]); conditional[rows[keep], ri] = q_cond
                selected = q_cond[:, None] <= CUTS[None, :]
                seq[np.ix_(rows[keep], np.arange(ri*40, (ri+1)*40))] = selected
                counts = selected.sum(axis=0)
            probability = np.clip((counts[None, :] - above[:, None]) / ties[:, None], 0, 1)
            max_budget_error = max(max_budget_error, float(np.max(abs(probability.sum(axis=0) - counts))))
            np.testing.assert_allclose(probability.sum(axis=0), counts, rtol=0, atol=1e-10)
            matched[rows] += probability.sum(axis=1) / 1600
            counts_all[oi, ri] = counts
            for ei, eta in enumerate(CUTS):
                records.append({'n_metals': int(order), 'rho_index': ri, 'eta_index': ei, 'rho': cut, 'eta': eta,
                                'pool_size': len(rows), 'filter1_kept_count': int(keep.sum()),
                                'sequential_selected_count': int(counts[ei]),
                                'matched_EFA_expected_count': float(probability[:, ei].sum()),
                                'fractionally_included_candidates': int(((probability[:, ei] > 0) & (probability[:, ei] < 1)).sum())})
    # EFA weight for candidate c at (order, rho, eta):
    # clip((selected_counts[order, rho, eta] - efa_above_counts[c]) / efa_boundary_tie_sizes[c], 0, 1)
    np.savez_compressed(OUT/'full_pool_selection_masks_and_budget_terms.npz',
                        compositions=pool.Composition.to_numpy(str), candidate_n_metals=pool.n_metals.to_numpy(int),
                        orders=orders, cuts=CUTS, selected_counts=counts_all,
                        sequential_mask_packbits=np.packbits(seq, axis=1, bitorder='big'),
                        filter1_mask_packbits=np.packbits(keep_all, axis=1, bitorder='big'),
                        efa_own_threshold_mask_packbits=np.packbits(own, axis=1, bitorder='big'),
                        filter1_midpoint_quantile=qb_all, efa_full_order_midpoint_quantile=qe_all,
                        conditional_efa_midpoint_quantile=conditional,
                        efa_above_counts=above_all, efa_boundary_tie_sizes=tie_all)
    pd.DataFrame(records).to_csv(OUT/'all_order_threshold_budgets.csv', index=False)
    return seq.mean(axis=1), matched, own.mean(axis=1), max_budget_error


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(HERE/'candidate_pool_scores.csv', float_precision='round_trip')
    frozen = (pd.read_csv(HERE/'frozen_scores_3301.csv', float_precision='round_trip')
              .set_index('Composition').loc[original.Composition].reset_index())
    assert len(original) == 3301 and original.Composition.is_unique
    np.testing.assert_array_equal(original.Composition, frozen.Composition)
    np.testing.assert_array_equal(original.Basin_score, frozen.B_raw)
    np.testing.assert_array_equal(original.Predicted_EFA, frozen.EFA_raw)

    reconstructed = reconstruct(original.copy(), OUT/'matched_screening_budgets.csv')
    raw_seq, raw_matched, raw_own, budget_error = budget_arrays(original)
    seq_index = (raw_seq - F0) / (1 - F0)
    matched_index = (raw_matched - F0) / (1 - F0)
    comparisons = {
        'joint index vs stored': (reconstructed.sequential_reconstructed, frozen.sequential_index),
        'matched-budget EFA vs stored': (reconstructed.efa_matched_frequency, frozen.EFA_matched_budget_index),
        'own-threshold EFA vs stored': (reconstructed.efa_threshold_frequency, frozen.EFA_threshold_frequency),
        'joint index from masks': (seq_index, reconstructed.sequential_reconstructed),
        'matched-budget EFA from masks': (matched_index, reconstructed.efa_matched_frequency),
        'own-threshold EFA from masks': (raw_own, reconstructed.efa_threshold_frequency)}
    errors = {}
    for name, (a, b) in comparisons.items():
        errors[name] = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        np.testing.assert_allclose(a, b, rtol=0, atol=2e-12, err_msg=name)

    all_scores = pd.DataFrame({
        'Composition': original.Composition, 'n_metals': original.n_metals.astype(int),
        'B_raw': frozen.B_raw, 'predicted_EFA_raw': frozen.EFA_raw,
        'sequential_raw_frequency': raw_seq, 'sequential_index': frozen.sequential_index,
        'efa_matched_budget_raw_frequency': raw_matched, 'efa_matched_budget_index': frozen.EFA_matched_budget_index,
        'efa_own_threshold_frequency': frozen.EFA_threshold_frequency,
        'reconstructed_sequential_index': reconstructed.sequential_reconstructed,
        'reconstructed_efa_matched_budget_index': reconstructed.efa_matched_frequency,
        'reconstructed_efa_own_threshold_frequency': raw_own})
    for method, (_, raw, _) in METHODS.items():
        all_scores[method + '_zero_frequency'] = np.isclose(all_scores[raw], 0, rtol=0, atol=TOL)
    all_scores.to_csv(OUT/'full_pool_baseline_scores.csv', index=False)
    full_ties = []
    for method, (_, raw, _) in METHODS.items():
        full_ties.append({'method': method, 'n_candidates': 3301,
                          'n_distinct_scores': int(all_scores[method].nunique()),
                          'n_zero_frequency_candidates': int(all_scores[method + '_zero_frequency'].sum()),
                          'minimum_score': float(all_scores[method].min()),
                          'maximum_score': float(all_scores[method].max())})
    pd.DataFrame(full_ties).to_csv(OUT/'full_pool_tie_summary.csv', index=False)

    records = pd.read_csv(HERE/'retention_records.csv', float_precision='round_trip')
    records = records.set_index('sample').loc[NEW_ORDER + LIT_ORDER].reset_index()
    paired = records.merge(all_scores, on='Composition', how='left', validate='many_to_one', suffixes=('', '_verified'))
    assert len(paired) == 12 and paired.Composition.nunique() == 11 and paired.sequential_index.notna().all()
    np.testing.assert_allclose(paired.sequential, paired.sequential_index, rtol=0, atol=1e-15)
    np.testing.assert_allclose(paired.EFA_matched_budget, paired.efa_matched_budget_index, rtol=0, atol=1e-15)
    np.testing.assert_allclose(paired.EFA_threshold_integration, paired.efa_own_threshold_frequency, rtol=0, atol=1e-15)
    paired['cohort'] = 'literature'; paired.loc[paired.this_work, 'cohort'] = 'new'
    for method in METHODS:
        paired[method + '_descending_rank_within_cohort'] = paired.groupby('cohort')[method].rank(ascending=False, method='average')
        paired[method + '_descending_rank_pooled'] = paired[method].rank(ascending=False, method='average')
    paired.to_csv(OUT/'retention_per_record_baselines.csv', index=False)

    results = []
    for cohort, g in [('new', paired.loc[paired.this_work]), ('literature', paired.loc[~paired.this_work]), ('pooled', paired)]:
        for method, (label, raw, definition) in METHODS.items():
            results.append({'cohort': cohort, 'method': method, 'method_label': label, 'score_definition': definition,
                            'endpoint': 'minimum matrix-to-nominal ratio; Cr-specific summary for Kong25, Su23 and Wang22',
                            'n_reports': len(g), 'n_unique_compositions': g.Composition.nunique(),
                            'n_source_labels': g.source.nunique(), 'n_dependency_groups': g.dependency_group.nunique(),
                            'spearman_rho': rho(g[method], g.r_min), 'n_distinct_scores': g[method].nunique(),
                            'n_zero_frequency_reports': int(g[method + '_zero_frequency'].sum()),
                            'zero_frequency_reports': ';'.join(g.loc[g[method + '_zero_frequency'], 'sample']),
                            'minimum_score': float(g[method].min()), 'maximum_score': float(g[method].max()),
                            'literature_calibration_overlap': cohort != 'new', 'descriptive_only': True})
    metrics = pd.DataFrame(results)
    expected = {'new': [.986, .880, .943], 'literature': [.986, .941, .986], 'pooled': [.910, .784, .789]}
    for cohort, target in expected.items():
        np.testing.assert_array_equal(np.round(metrics.loc[metrics.cohort.eq(cohort), 'spearman_rho'], 3), target)
    metrics.to_csv(OUT/'retention_correlations_and_ties.csv', index=False)
    write_json(OUT/'selection_array_schema.json', {
        'packed_bits': 'big-endian; unpack axis 1 with counts 1600 for the joint screen, 40 for Filter 1 and own-threshold EFA',
        'threshold_axis': 'joint-screen bit index = rho_index * 40 + eta_index',
        'matched_weight_formula': 'clip((selected_counts[order_index,rho_index,eta_index] - efa_above_counts[candidate]) / efa_boundary_tie_sizes[candidate],0,1)',
        'composition_order': 'row order of the compositions array; candidate_n_metals gives the cation order',
        'conditional_efa_midpoint_quantile': 'NaN where the candidate is outside Filter 1 at that rho'})

    print(metrics[['cohort', 'method', 'spearman_rho', 'n_distinct_scores', 'n_zero_frequency_reports']].to_string(index=False))
    print(json.dumps({'passed': True, 'max_score_errors': errors, 'matched_budget_max_error': budget_error}, indent=2))


if __name__ == '__main__':
    main()
