"""Verify optimized MCDM, exact tail mass and direct-HV tie probabilities."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.stats import rankdata
from analyse_mcdm_uncertainty import BASE,ROOT,OUT,cvar,hv_values
sys.path.insert(0,str(BASE/'01_method_implementation'));import mcdm
import fast_mcdm
from direct_hv_uncertainty import direct_mixture,hv_masks
def main():
    np.testing.assert_allclose(cvar(np.array([0.,1.,3.]),np.array([.9,.075,.025]),.9),1.5,rtol=0,atol=1e-12)
    np.testing.assert_allclose(cvar(np.array([0.,1.,3.]),np.array([.9,.075,.025]),.95),2,rtol=0,atol=1e-12)
    master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
    with np.load(OUT/'criterion_draws.npz',allow_pickle=False) as z:crit=z['values']
    # Full-order API comparison uses candidate percentiles and three saved EFA draw streams.
    old=ROOT.parent/'NPJ_COMPUTATIONAL_VALIDATION'
    pool=pd.read_csv(ROOT/'01_screening_methods/candidate_scores.csv',float_precision='round_trip')
    checked=0;err=0.
    for n,g in pool.groupby('n_metals'):
        x=g[['Basin percentile','EFA percentile']].to_numpy()
        for w in [0.,.1,.5,.87,1.]:
            expected=mcdm.scores(x,w=w);actual,_=fast_mcdm.scores(x,w=w)
            for k,v in expected.items():
                np.testing.assert_allclose(actual[k],v,atol=1e-12,rtol=0,err_msg=(n,w,k));err=max(err,float(np.max(abs(actual[k]-v))))
            checked+=1
    sys.path.insert(0,str(ROOT/'08_uncertainty_and_robustness'))
    from source_inputs.load_inputs import draws
    from source_inputs.propagate_scores import calc_draws
    raw=draws()
    for n in [5,8,9,10]:
        g=pool[pool.n_metals.eq(n)]
        propagated=calc_draws(g['Basin support'].to_numpy(),raw[[0,77,2024]][:,g.index.to_numpy()])
        for d in range(3):
            pe=1-(rankdata(-np.round(propagated[d,:,0].astype(float),8),method='average')-.5)/len(g)
            x=np.c_[g['Basin percentile'].to_numpy(),pe]
            for w in [.1,.5,.87]:
                expected=mcdm.scores(x,w=w);actual,_=fast_mcdm.scores(x,w=w)
                for key,v in expected.items():
                    np.testing.assert_allclose(actual[key],v,rtol=0,atol=1e-12);err=max(err,float(np.max(abs(actual[key]-v))))
                checked+=1
    # Independent exact set API tests on three measured-cohort draws.
    ids=master.index[master.this_work].to_numpy();n=len(ids);card=np.array([int(i).bit_count() for i in range(1<<n)])
    endpoint=np.zeros(1<<n);y=master.loc[ids,'r_min'].to_numpy()
    for mask in range(1,1<<n):endpoint[mask]=np.mean(y[[i for i in range(n) if mask&(1<<i)]])
    mix,expected=direct_mixture(crit[[0,77,2024]][:,ids],card,endpoint)
    for j,d in enumerate([0,77,2024]):
        x=crit[d,ids]
        hv=hv_masks(x)
        for mask in range(1,1<<n):np.testing.assert_allclose(hv[mask],mcdm.hypervolume(x[[i for i in range(n) if mask&(1<<i)]]),atol=1e-12,rtol=0)
        for method,name in enumerate(['HV greedy','HV environmental']):
            for k in range(1,n+1):
                result=mcdm.choose_set(x,k,name)
                val=sum(p*y[sel].mean() for sel,p in zip(result['sets'],result['probabilities']))
                np.testing.assert_allclose(expected[j,method,k-1],val,atol=1e-12,rtol=0)
    table=pd.read_csv(OUT/'mcdm_uncertainty_budget_performance.csv')
    assert table.expected_regret.min()>-1e-10
    assert (table.CVaR95>=table.CVaR90-1e-10).all()
    assert (table.CVaR90>=table.expected_regret-1e-10).all()
    assert (table.worst_observed_regret>=table.CVaR95-1e-10).all()
    for _,g in table.groupby(['source','cohort','endpoint','method']):
        final=g[g.k==g.n];np.testing.assert_allclose(final.expected_regret,0,atol=1e-10);np.testing.assert_allclose(final.optimal_shortlist_probability,1,atol=1e-10)
    for file in OUT.glob('*_measured_scores.npz'):
        with np.load(file,allow_pickle=False) as z:
            a=z['scores'];names=z['methods'].tolist()
        equivalences=[('WSM','Compromise L1'),('WSM','Generalized mean r=1'),('WPM','Generalized mean r=0'),('Harmonic','Generalized mean r=-1'),('Chebyshev','Compromise Linf')]
        if file.name.startswith('EFA_only'):equivalences.extend([('WSM','Borda'),('Chebyshev','Generalized minimum')])
        for x,y in equivalences:
            np.testing.assert_array_equal(rankdata(a[:,names.index(x)],axis=1),rankdata(a[:,names.index(y)],axis=1),err_msg=(file.name,x,y))
    result=dict(passed=True,full_order_scorer_weight_checks=checked,max_absolute_scorer_difference=err,direct_HV_set_cases=36,partial_tail_mass_CVaR_tests=2,regret_and_probability_bound_checks='passed')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
