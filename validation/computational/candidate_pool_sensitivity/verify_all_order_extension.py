"""Verify the larger all-order draw table and optimized metric implementation."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from run_pool_analysis import HERE,all_counts
from extend_all_order_stability import configurations,evaluate

def main():
    rng=np.random.default_rng(20261221)
    for order,fraction,size,b,e,original in configurations()[::3]:
        pools=np.array([rng.choice(len(b),size,replace=False) for _ in range(5)])
        observed=evaluate(b,e,original,pools)
        for row,ix in zip(observed,pools):
            a=all_counts(b[ix],e[ix]);z=original[ix];k=max(1,int(np.ceil(.1*len(ix))))
            ta=a>=np.sort(a)[-k];tz=z>=np.sort(z)[-k]
            rho=spearmanr(a,z).statistic if np.ptp(a) and np.ptp(z) else np.nan
            expected=[rho,np.sum(ta&tz)/np.sum(ta|tz),np.sum(ta&tz)/np.sum(tz),np.mean(a==0),np.sum(ta),np.mean(abs(a-z))/1600]
            np.testing.assert_allclose(row,expected,atol=1e-12,rtol=0,equal_nan=True)
    d=pd.read_csv(HERE/'all_order_pool_stability.csv')
    assert len(d)==340000
    sizes=d.groupby(['order','size']).size()
    assert len(sizes)==34 and sizes.eq(10000).all()
    assert d.groupby(['order','size']).replicate.nunique().eq(10000).all()
    for key,g in d.groupby(['order','fraction']):
        assert len(g)==10000 and g['size'].nunique()==1
        assert g.jaccard.between(0,1).all() and g.top_recovery.between(0,1).all()
    s=pd.read_csv(HERE/'all_order_pool_stability_summary.csv')
    assert len(s)==34 and s.replicates.eq(10000).all()
    print('Verified all-order extension: 340000 draws,34 unique sizes,metric implementation and summary counts.')
if __name__=='__main__':main()
