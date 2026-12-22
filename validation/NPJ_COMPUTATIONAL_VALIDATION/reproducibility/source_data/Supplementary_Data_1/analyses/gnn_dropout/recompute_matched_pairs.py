"""Recompute the Fig. 4A matched-pair index differences from the stored dropout predictions.

full_pool_draws_seed_*.npz hold 1,000 Monte Carlo dropout passes per seed
(seeds 42, 123, 2024, 2025 and 2026) of GNN-predicted EFA for all 220 HEC9
and 66 HEC10 candidates. Filter-1 support is held at its stored values. For
each pass the joint-selection index of HEC9 Sc, HEC9 Y, HEC10 Re+Sc and
HEC10 Re+Y is recomputed and compared with data/figure4/query_indices_by_pass.csv.

Usage: python analyses/gnn_dropout/recompute_matched_pairs.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import ROOT, read_pool, target_frequency  # noqa: E402

SEEDS = [42, 123, 2024, 2025, 2026]
QUERIES = {'I_HEC9_Sc': '(HfMoNbScTaTiVWZr)C9', 'I_HEC9_Y': '(HfMoNbTaTiVWYZr)C9',
           'I_HEC10_ReSc': '(HfMoNbReScTaTiVWZr)C10', 'I_HEC10_ReY': '(HfMoNbReTaTiVWYZr)C10'}


def main():
    pool = read_pool().set_index('Composition')
    stored = pd.read_csv(ROOT/'data/figure4/query_indices_by_pass.csv', float_precision='round_trip')
    rows = []
    for seed in SEEDS:
        with np.load(HERE/f'full_pool_draws_seed_{seed}.npz', allow_pickle=False) as z:
            scores, compositions, orders = z['scores'], z['compositions'], z['orders']
        basin = pool.loc[compositions, 'Basin_score'].to_numpy()
        columns = {}
        for name, comp in QUERIES.items():
            order = int(comp.rsplit('C', 1)[1])
            members = np.flatnonzero(orders == order)
            local = int(np.flatnonzero(compositions[members] == comp)[0])
            columns[name] = np.array([target_frequency(basin[members], scores[p, members], local)
                                      for p in range(len(scores))])
        for p in range(len(scores)):
            rows.append({'seed': seed, 'pass_within_seed': p + 1, **{k: v[p] for k, v in columns.items()}})
        print(f'seed {seed}: {len(scores)} passes', flush=True)
    result = pd.DataFrame(rows)
    result['delta_I_HEC9'] = result.I_HEC9_Sc - result.I_HEC9_Y
    result['delta_I_HEC10'] = result.I_HEC10_ReSc - result.I_HEC10_ReY
    assert len(result) == len(stored) == 5000
    np.testing.assert_array_equal(result.seed, stored.seed)
    np.testing.assert_array_equal(result.pass_within_seed, stored.pass_within_seed)
    for column in list(QUERIES) + ['delta_I_HEC9', 'delta_I_HEC10']:
        np.testing.assert_allclose(result[column], stored[column], rtol=0, atol=1e-12, err_msg=column)
    for pair in ['HEC9', 'HEC10']:
        d = result['delta_I_' + pair].to_numpy()
        counts = (int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum()))
        q05, q50, q95 = np.quantile(d, [.05, .5, .95])
        print(f'{pair}: Sc favoured/tied/Y favoured = {counts}; median {q50:.2f}; 5th-95th [{q05:.2f}, {q95:.2f}]')
    print('All 5,000 passes match data/figure4/query_indices_by_pass.csv.')


if __name__ == '__main__':
    main()
