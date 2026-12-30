"""Independent checks of the optimized screen and exact pool aggregation."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr
from run_pool_analysis import HERE,DATA,CUTS,all_counts,focus_counts,index
def reference(b,e):
    qb=(rankdata(-np.round(b,8),method='average')-.5)/len(b)
    counts=np.zeros(len(b),int)
    for alpha in CUTS:
        use=np.flatnonzero(qb<=alpha)
        if len(use):
            qe=(rankdata(-np.round(e[use],8),method='average')-.5)/len(use)
            counts[use]+=(qe[:,None]<=CUTS[None,:]).sum(1)
    return counts
def main():
    rng=np.random.default_rng(20261221);tested=0
    for n in [3,4,6,11,22,66,220]:
        for rep in range(5):
            b=np.round(rng.normal(size=n),1);e=np.round(rng.normal(size=n),1)
            actual=reference(b,e)
            np.testing.assert_array_equal(actual,all_counts(b,e))
            np.testing.assert_array_equal(actual[:3],focus_counts(b,e))
            tested+=1
    p=pd.read_csv(DATA/'frozen_scores_3301.csv',float_precision='round_trip')
    for n,g in p.groupby('n_metals'):
        counts=all_counts(g.B_raw.round(8).to_numpy(),g.EFA_raw.round(8).to_numpy())
        np.testing.assert_allclose(index(counts),g.sequential_index,rtol=0,atol=2e-12)
    exact=pd.read_csv(HERE/'exact_size_matched_rho_distribution.csv')
    assert exact.pool_frequency.sum()==8617287 and np.isclose(exact.frequency.sum(),1)
    s=json.loads((HERE/'exact_summary.json').read_text())
    assert s['order9_pools']*s['order10_pools']==8617287
    np.testing.assert_allclose(np.average(exact.rho,weights=exact.pool_frequency),s['mean'],atol=1e-12)
    d=pd.read_csv(HERE/'restricted_backbone_scores.csv');f=d[d['sample']!='other']
    y=pd.read_csv(DATA/'retention_records.csv').set_index('Composition').loc[f.composition,'r_min']
    np.testing.assert_allclose(spearmanr(f.joint_count,y).statistic,s['restricted_backbone_rho'],atol=1e-12)
    print('Verified',tested,'random/tied screens, all 3301 original indices, and exact aggregation for 8617287 pools.')
if __name__=='__main__':main()
