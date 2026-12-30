"""Six-sample scores, ranks and selection budgets (Section S26).

Checks the six samples' joint-index and EFA-percentile scores against
baseline_scores.csv, recomputes the radius rules from the descriptor workbook,
reproduces the six-sample Spearman correlations, and enumerates every pooled
budget (k = 1-6) and within-order budget (1-3 per order). Boundary ties are
included with equal fractional weights.

Usage: python analyses/selection_budget/scripts/verify_ranks_and_budgets.py
Output: analyses/selection_budget/reproduced/
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ANALYSIS = Path(__file__).resolve().parents[1]
ROOT = ANALYSIS.parents[1]
IN = ANALYSIS / 'inputs'
OUT = ANALYSIS / 'reproduced'
BUDGETS = {'pooled_budgets': [1, 2, 3, 4, 5, 6], 'within_order_budgets': [1, 2, 3]}
REPORTED_RHO = {'sequential': 0.9856107606091624, 'EFA_percentile': 0.942857142857143,
                'Y_absence': 0.8783100656536799, 'negative_radius_mismatch': 0.8285714285714287,
                'negative_radius_ratio': 0.8783100656536799, 'negative_max_radius_mismatch': 0.8285714285714287}
NAMES = ['HEC9 Re', 'HEC9 Sc', 'HEC9 Y', 'HEC10 Re+Sc', 'HEC10 Sc+Y', 'HEC10 Re+Y']
METHODS = ['sequential', 'EFA_percentile']


def read(name):
    return pd.read_csv(IN/name, float_precision='round_trip')


def save(frame, name):
    frame.to_csv(OUT/name, index=False, float_format='%.17g')


def metals(composition):
    return re.findall(r'[A-Z][a-z]?', re.search(r'\(([^)]+)\)', composition).group(1))


def fractional_weights(scores, k):
    scores = np.asarray(scores, dtype=float)
    assert 1 <= k <= len(scores) and np.isfinite(scores).all()
    boundary = np.sort(scores)[::-1][k-1]
    above = scores > boundary
    tied = scores == boundary
    weights = above.astype(float)
    weights[tied] = (k-int(above.sum()))/int(tied.sum())
    np.testing.assert_allclose(weights.sum(), k, rtol=0, atol=1e-14)
    return weights, float(boundary), int(tied.sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = BUDGETS
    cohort = pd.read_csv(ROOT/'analyses/candidate_pool_deletion/inputs/six_specimen_fullprecision.csv', float_precision='round_trip')
    assert list(cohort['sample']) == NAMES and cohort.Composition.is_unique
    assert set(cohort.loc[cohort.near_background_Y,'sample']) == {'HEC9 Y','HEC10 Re+Y','HEC10 Sc+Y'}
    baseline = read('baseline_scores.csv').set_index('Composition')
    features = pd.read_csv(ROOT/'screening/classical_chemistry_features.csv', float_precision='round_trip').set_index('Composition')
    for _, row in cohort.iterrows():
        source = baseline.loc[row.Composition]
        for target, origin in [('r_min','r_min'),('sequential','joint_index'),
                               ('EFA_percentile','efa_priority')]:
            assert abs(row[target]-source[origin]) < 1e-14
    workbook = pd.read_excel(ROOT/'release_artifacts/descriptor_sources/Descriptors-2.xlsx')
    radius = {}
    for _, row in workbook.iterrows():
        carbide = str(row['Binary Carbide'])
        match = re.match(r'([A-Z][a-z]?)',carbide)
        if match and carbide != 'C':
            radius[match.group(1)] = float(row['Atomic Radius/ pm'])
    stored_radius = pd.read_csv(ROOT/'analyses/classical_chemistry/elemental_radii.csv').set_index('element')
    for element, row in stored_radius.iterrows():
        assert radius[element] == row.atomic_radius_pm
    radius_checks = []
    for idx, row in cohort.iterrows():
        elements = metals(row.Composition)
        rr = np.array([radius[e] for e in elements])
        mean = rr.mean()
        values = {'negative_radius_mismatch': -100*np.sqrt(np.mean((1-rr/mean)**2)),
                  'negative_radius_ratio': -rr.max()/rr.min(),
                  'negative_max_radius_mismatch': -(rr.max()-rr.min())/mean,
                  'Y_absence': int('Y' not in elements)}
        old = features.loc[row.Composition]
        refs = {'negative_radius_mismatch': -old.delta_r_percent,
                'negative_radius_ratio': -old.radius_ratio,
                'negative_max_radius_mismatch': -old.max_pair_radius_mismatch,
                'Y_absence': old.Y_absent}
        for name, value in values.items():
            assert abs(value-refs[name]) < 1e-12, (row['sample'], name)
            cohort.loc[idx,name] = value
        radius_checks.append({'sample':row['sample'],'elements':';'.join(elements),
                              'radii_pm':';'.join(format(x,'.17g') for x in rr),
                              'mean_radius_pm':float(mean),**values})
    coefficients = []
    keys = METHODS+['Y_absence','negative_radius_mismatch','negative_radius_ratio','negative_max_radius_mismatch']
    for key in keys:
        value = float(spearmanr(cohort[key],cohort.r_min).statistic)
        ref = REPORTED_RHO[key]
        assert abs(value-ref) < 1e-14, (key,value,ref)
        coefficients.append({'score':key,'n':6,'n_source_groups':1,'rho_recomputed':value,
                             'rho_reported':ref,'absolute_difference':abs(value-ref),
                             'display_rho':f'{value:.3f}', 'outcome_convention':'original_numeric'})
    cohort['outcome_rank_descending'] = rankdata(-cohort.r_min,method='average')
    for key in METHODS:
        cohort[key+'_rank_descending'] = rankdata(-cohort[key],method='average')
    np.testing.assert_array_equal(cohort.sequential_rank_descending,[1,2,5.5,3,5.5,4])
    np.testing.assert_array_equal(cohort.EFA_percentile_rank_descending,[1,3,6,2,5,4])
    for key in ['sequential','EFA_percentile','Y_absence','negative_radius_ratio']:
        cohort['rho_'+key] = next(row['rho_recomputed'] for row in coefficients if row['score']==key)
    save(cohort.sort_values('r_min',ascending=False,kind='stable'),'main_rank_records.csv')
    save(cohort,'rank_records_original_snapshot_order.csv')
    save(pd.DataFrame(coefficients),'coefficient_verification.csv')
    save(pd.DataFrame(radius_checks),'radius_source_verification.csv')

    weights, summaries = [], []
    for k in protocol['pooled_budgets']:
        method_weights = {}; summary = {'k':k,'n_eligible_measured_specimens':6,'outcome_convention':'original_numeric'}
        for method in METHODS:
            w,boundary,tie_size = fractional_weights(cohort[method],k)
            method_weights[method] = w
            summary['mean_r_min_'+method] = float(np.dot(w,cohort.r_min)/k)
            summary['expected_NB_count_'+method] = float(w[cohort.near_background_Y].sum())
            summary['boundary_tie_size_'+method] = tie_size
            for (_,row),weight in zip(cohort.iterrows(),w):
                weights.append({'k':k,'method':method,'sample':row['sample'],'Composition':row.Composition,
                                'score':row[method],'inclusion_weight':weight,'r_min':row.r_min,
                                'near_background_Y':bool(row.near_background_Y),
                                'boundary_score':boundary,'boundary_tie_size':tie_size})
        summary['delta_sequential_minus_EFA'] = summary['mean_r_min_sequential']-summary['mean_r_min_EFA_percentile']
        summary['difference_uses_NB_weights'] = bool(np.any(np.abs((method_weights['sequential']-method_weights['EFA_percentile'])[cohort.near_background_Y])>1e-14))
        summary['contains_NB_outcome'] = bool(max(summary['expected_NB_count_sequential'],summary['expected_NB_count_EFA_percentile'])>0)
        summaries.append(summary)
    save(pd.DataFrame(weights),'pooled_budget_inclusion_weights.csv')
    save(pd.DataFrame(summaries),'pooled_budget_summary.csv')

    within_ranks = []; within_weights = []; within_summary = []
    expected_orders = {9:['HEC9 Re','HEC9 Sc','HEC9 Y'],10:['HEC10 Re+Sc','HEC10 Re+Y','HEC10 Sc+Y']}
    for n,part in cohort.groupby('n_metals',sort=True):
        for method in METHODS:
            assert list(part.sort_values(method,ascending=False)['sample']) == expected_orders[n]
            ranks = rankdata(-part[method],method='average')
            for (_,r),rank in zip(part.iterrows(),ranks):
                within_ranks.append({'n_metals':n,'method':method,'sample':r['sample'],'score':r[method],'within_order_rank':rank,'near_background_Y':bool(r.near_background_Y)})
    for m in protocol['within_order_budgets']:
        summary = {'selected_per_order':m,'total_budget':2*m,'n_eligible_measured_specimens':6,'outcome_convention':'original_numeric'}
        per_method = {}
        for method in METHODS:
            all_weights = pd.Series(0.0,index=cohort.index)
            for n,part in cohort.groupby('n_metals',sort=True):
                w,boundary,tie_size = fractional_weights(part[method],m)
                all_weights.loc[part.index] = w
                for (_,r),weight in zip(part.iterrows(),w):
                    within_weights.append({'selected_per_order':m,'total_budget':2*m,'method':method,
                                           'n_metals':n,'sample':r['sample'],'inclusion_weight':weight,
                                           'r_min':r.r_min,'near_background_Y':bool(r.near_background_Y)})
            per_method[method] = all_weights
            summary['mean_r_min_'+method] = float(np.dot(all_weights,cohort.r_min)/(2*m))
            summary['expected_NB_count_'+method] = float(all_weights[cohort.near_background_Y].sum())
        np.testing.assert_array_equal(per_method['sequential'],per_method['EFA_percentile'])
        summary['identical_membership_weights'] = True
        summary['delta_sequential_minus_EFA'] = summary['mean_r_min_sequential']-summary['mean_r_min_EFA_percentile']
        within_summary.append(summary)
    save(pd.DataFrame(within_ranks),'within_order_rank_records.csv')
    save(pd.DataFrame(within_weights),'within_order_budget_inclusion_weights.csv')
    save(pd.DataFrame(within_summary),'within_order_budget_summary.csv')
    assert abs(summaries[1]['mean_r_min_sequential']-.5805)<1e-14
    assert abs(summaries[1]['mean_r_min_EFA_percentile']-.4105)<1e-14
    assert summaries[4]['delta_sequential_minus_EFA'] < 0 and summaries[4]['difference_uses_NB_weights']
    print(pd.DataFrame(coefficients)[['score','rho_recomputed']].to_string(index=False))
    print(pd.DataFrame(summaries)[['k','mean_r_min_sequential','mean_r_min_EFA_percentile','delta_sequential_minus_EFA','difference_uses_NB_weights']].to_string(index=False))
    print(pd.DataFrame(within_summary)[['selected_per_order','mean_r_min_sequential','mean_r_min_EFA_percentile']].to_string(index=False))


if __name__ == '__main__':
    main()
