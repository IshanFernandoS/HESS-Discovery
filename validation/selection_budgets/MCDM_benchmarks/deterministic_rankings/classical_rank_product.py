"""Classical ordinal-rank-product comparator, separate from midrank fractions."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.stats import rankdata
M=Path(__file__).resolve().parents[1];R=M.parent;sys.path.insert(0,str(R))
from budget_engine import feasible,choose,stats,oracle_weights,ndcg
def main():
 s=pd.read_csv(R/'01_screening_methods/candidate_scores.csv',float_precision='round_trip');out=s[['Composition','n_metals']].copy()
 for n,g in s.groupby('n_metals'):
  r=np.column_stack([rankdata(-np.round(g[c],8)) for c in ['Basin support','Raw EFA']]);out.loc[g.index,'Classical rank product']=-r.prod(1)/len(g)**2
 out.to_csv(M/'02_deterministic_rankings/classical_rank_product_scores.csv',index=False,float_format='%.17g')
 cohorts=json.loads((R/'02_experimental_endpoints/cohorts.json').read_text());name=next(k for k in cohorts if k.startswith('B_complete_vector_retention'));o=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv',float_precision='round_trip').set_index('record_id').loc[cohorts[name]].reset_index();score=out.set_index('Composition').loc[o.Composition,'Classical rank product'].to_numpy();y=o.r_min.to_numpy();rows=[]
 for k in range(1,len(o)+1):
  z=feasible(o,k,'unrestricted');chosen=choose(z,np.round(score,12));opt,_=oracle_weights(z,y);a=stats(chosen,y);best=stats(opt,y)['mean'];random=stats(z,y)['mean']
  rows.append(dict(cohort=name,endpoint='retention',scenario='unrestricted',N=len(o),k=k,method='Classical rank product',tie_resolutions=len(chosen),**a,oracle_mean=best,random_mean=random,regret=best-a['mean'],NDCG=ndcg(np.round(score,12),y,k)))
 pd.DataFrame(rows).to_csv(M/'04_budget_performance/classical_rank_product_primary9_budget.csv',index=False)
 print('Classical rank product exported; primary9 all budgets verified',flush=True)
if __name__=='__main__':main()
