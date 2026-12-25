"""Compare frozen new HEC5-only predictions with stored atomistic EFA, per order."""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr,kendalltau
R=Path(__file__).resolve().parent
def main():
 old=pd.read_csv(R/'HEC_next_runs/inputs/external_efa.csv').rename(columns={'MACE_EFA':'MACE_rep','CHGNet_EFA':'CHGNet_rep'})
 complete=R.parent/'reproducibility/yfree_extension/Y_free_scores.csv'
 rows=[]
 if complete.exists():
  extra=pd.read_csv(complete);allrows=pd.concat([old,extra],ignore_index=True).drop_duplicates('composition',keep='first')
 else:allrows=old
 sources={}
 for seed in [11,23,42]:sources[f'selected_GNN_{seed}']=pd.read_csv(R/'search'/f'predictions_{seed}.csv').set_index('Composition').prediction
 sources['selected_GNN_ensemble']=pd.concat(list(sources.values()),axis=1).mean(axis=1)
 for arm in 'AB':
  vec=[pd.read_csv(R/'task2'/f'{arm}_{seed}'/'predictions_3301.csv').set_index('Composition').gnn for seed in [11,23,42,71,101,131,151,173,191,223]]
  sources[f'fixed_{arm}_ensemble']=pd.concat(vec,axis=1).mean(axis=1)
 for cohort,data in [('all_stored',allrows),('archived_50',old),('complete_Y_free',allrows[~allrows.composition.str.contains('Y')])]:
  for n,g in data.groupby('cation_order'):
   if len(g)<3:continue
   for label,p in sources.items():
    y=p.loc[g.composition].to_numpy()
    consensus=g[['MACE_rep','CHGNet_rep']].rank().mean(axis=1)
    for model,x in [('MACE',g.MACE_rep),('CHGNet',g.CHGNet_rep),('consensus',consensus)]:
     rows.append(dict(cohort=cohort,order=n,n=len(g),predictor=label,proxy=model,rho=spearmanr(y,x).statistic,tau=kendalltau(y,x).statistic))
 pd.DataFrame(rows).to_csv(R/'proxy_rank_comparisons.csv',index=False)
if __name__=='__main__':main()
