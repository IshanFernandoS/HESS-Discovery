"""Standalone full-pool draw inputs, with no earlier validation-directory dependency."""
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd
from .propagate_scores import calc_draws
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def pool():
    data=pd.read_csv(ROOT/'01_screening_methods/candidate_scores.csv',float_precision='round_trip')
    return data.rename(columns={'Raw EFA':'EFA_raw','Basin support':'B_raw','Basin percentile':'Filter1_percentile','EFA percentile':'EFA_percentile','Joint index':'sequential_index'})
@lru_cache(1)
def draws():
    columns=pd.read_csv(HERE/'draw_columns.csv');data=pool()
    np.testing.assert_array_equal(columns.Composition.iloc[:3301],data.Composition)
    raw=np.concatenate([np.load(HERE/f'draws_seed_{seed}.npy',mmap_mode='r') for seed in [11,23,42,71,101]])
    assert raw.shape[0]==5000
    return raw[:,:3301]
def order_scores(n):
    p=pool();g=p[p.n_metals.eq(n)]
    return calc_draws(g.B_raw.to_numpy(),draws()[:,g.index.to_numpy()])
