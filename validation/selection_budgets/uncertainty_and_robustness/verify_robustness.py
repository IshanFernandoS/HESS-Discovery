"""Independent exact enumeration checks for MC dropout budget summaries."""
from pathlib import Path
import numpy as np,pandas as pd
from uncertainty_budgets import ROOT,OLD,OUT,METHODS,get_scores,subset_values,subset_mixture
import sys
sys.path.insert(0,str(ROOT))
from budget_engine import masks,choose
def main():
    master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
    scores=get_scores(master)
    f=master[master.same_scope_complete_vector_available.astype(bool)]
    y=f.r_min.to_numpy();bits,card,vals=subset_values(y)
    subset=scores[[0,77,2024]][:,:,f.index]
    mixture,expected=subset_mixture(subset,bits,card,vals[:,0])
    for draw in range(len(subset)):
        for method in range(len(METHODS)):
            for k in range(1,len(f)+1):
                z=choose(masks(len(f),k),subset[draw,method]);value=np.mean(z@y/k)
                np.testing.assert_allclose(expected[draw,method,k-1],value,atol=1e-12,rtol=0)
    # All tied scores must give the exact random-shortlist expectation.
    mix,exp=subset_mixture(np.zeros((3,1,len(f))),bits,card,vals[:,0])
    np.testing.assert_allclose(exp,y.mean(),atol=1e-12,rtol=0)
    for k in range(1,len(f)+1):
        w=mix[0,bits[card==k]];np.testing.assert_allclose(w,1/len(w),atol=1e-12)
    table=pd.read_csv(OUT/'dropout_budget_performance.csv')
    for _,g in table.groupby(['cohort','endpoint','method']):
        final=g[g.k==g.n]
        assert len(final)==1 and abs(final.expected_regret.item())<1e-12
        np.testing.assert_allclose(final.zero_regret_probability,1,atol=1e-10)
    d=pd.read_csv(OUT/'fixed_score_sensitivity_performance.csv')
    a=d[(d.cohort=='complete_vector_9')&(d.endpoint=='r_min')&(d.sensitivity=='original')&(d.k==3)]
    np.testing.assert_allclose(a[a.method=='Joint index']['mean'],.659,atol=1e-12)
    np.testing.assert_allclose(a[a.method=='Raw EFA']['mean'],.639,atol=1e-12)
    assert table.expected_regret.min()>-1e-10
    assert table.optimal_shortlist_probability.between(-1e-10,1+1e-10).all()
    print(f'Verified {len(subset)*len(METHODS)*len(f)} independent draw/method/budget cases, exact all-tie allocation, endpoint budget limits and fixed k3 values.')
if __name__=='__main__':main()
