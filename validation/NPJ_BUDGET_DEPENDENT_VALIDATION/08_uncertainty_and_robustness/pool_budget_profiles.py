"""Budget sensitivity to the prior 10000-replicate experimental pool reductions."""
from pathlib import Path
import numpy as np,pandas as pd
from uncertainty_budgets import ROOT,OLD,OUT,subset_values,subset_mixture,wquant
def main():
    master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
    frame=master[master.this_work].copy()
    rows=[]
    source=OUT/'candidate_pool_inputs'
    if not source.exists():source=OLD/'02_candidate_pool_sensitivity'
    for file in sorted(source.glob('random_*.csv.gz')):
        n9,n10=[int(x) for x in file.name.split('.')[0].split('_')[1:]]
        d=pd.read_csv(file);score=np.empty((len(d),2,len(frame)))
        score[:,0,:]=d[frame['sample'].tolist()].to_numpy()
        score[:,1,:]=frame.EFA_raw.to_numpy()
        for endpoint in ['r_min','N_eff_over_n']:
            y=frame[endpoint].to_numpy();bits,card,values=subset_values(y)
            mix,expected=subset_mixture(score,bits,card,values[:,0])
            for m,name in enumerate(['Pool-specific joint index','Frozen raw EFA']):
                for k in range(1,len(frame)+1):
                    allowed=bits[card==k];w=mix[m,allowed];np.testing.assert_allclose(w.sum(),1,atol=1e-10)
                    means=values[allowed,0];oracle=np.sort(y)[-k:].mean()
                    delta=expected[:,0,k-1]-expected[:,1,k-1]
                    rows.append(dict(n9=n9,n10=n10,endpoint=endpoint,method=name,k=k,cohort='new_6',pool_draws=len(d),expected_mean=float(w@means),expected_regret=float(w@(oracle-means)),mean_performance_p05=wquant(means,w,.05),mean_performance_p95=wquant(means,w,.95),mean_delta_joint_minus_EFA=float(delta.mean()),delta_joint_minus_EFA_p05=float(np.quantile(delta,.05)),delta_joint_minus_EFA_p95=float(np.quantile(delta,.95))))
    pd.DataFrame(rows).to_csv(OUT/'candidate_pool_budget_profiles.csv',index=False)
    cols=['record_id','Composition','n_metals','r_min','N_eff_over_n','r_min_reported_yerror','r_min_uncertainty_definition','retention_scope','near_background_convention','same_scope_complete_vector_available']
    m=master[[c for c in cols if c in master.columns]].copy()
    m['region_level_resampling_status']='Stored summary means and SDs do not supply complete paired region vectors or synthesis replication.'
    m.to_csv(OUT/'experimental_uncertainty_scope.csv',index=False)
    print('Pool-profile budgets and measurement uncertainty scope complete.',flush=True)
if __name__=='__main__':main()
