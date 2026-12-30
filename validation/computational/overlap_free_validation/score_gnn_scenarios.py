"""Evaluate chemistry-excluded GNN fits at fixed candidate universes."""
from pathlib import Path
import hashlib,json,sys
import pandas as pd,numpy as np
from scipy.stats import rankdata,spearmanr,kendalltau
R=Path(__file__).resolve().parents[1];D=R/'03_overlap_free_validation'
sys.path.insert(0,str(R/'04_hec5_only_gnn'))
from evaluate_transfer import screen
SOURCE=R/'reproducibility/source_data/Supplementary_Data_1'
def main():
 pool=pd.read_csv(SOURCE/'screening/frozen_scores_3301.csv',float_precision='round_trip').set_index('Composition')
 supports=pd.read_csv(D/'phase_support_scenarios.csv',float_precision='round_trip').set_index('Composition').loc[pool.index]
 rec=pd.read_csv(SOURCE/'screening/retention_records.csv')
 seeds=[11,23,42,71,101,131,151,173,191,223]
 results=[];candidates=[]
 def score(name,seed,efa,support):
  I,selected=screen(support,efa,pool.n_metals.to_numpy())
  qe=np.empty(len(pool));qb=qe.copy()
  for _,g in pool.groupby('n_metals'):
   ix=pool.index.get_indexer(g.index);qe[ix]=1-(rankdata(-np.round(efa[ix],8))-.5)/len(ix);qb[ix]=1-(rankdata(-np.round(support[ix],8))-.5)/len(ix)
  scores={'joint':I,'raw_EFA':efa,'EFA_percentile':qe,'minimum':np.minimum(qe,qb),'arithmetic':(qe+qb)/2}
  for cohort,rr in [('complete_vector',rec[rec.endpoint_classification=='complete_vector_minimum']),('pooled_reports',rec),('literature',rec[~rec.this_work]),('new',rec[rec.this_work])]:
   ix=pool.index.get_indexer(rr.Composition);target=rr.r_min.to_numpy()
   for method,x in scores.items():results.append(dict(scenario=name,seed=seed,cohort=cohort,method=method,n=len(rr),unique_chemistries=rr.Composition.nunique(),rho=spearmanr(x[ix],target).statistic,tau=kendalltau(x[ix],target).statistic))
  candidates.append(pd.DataFrame(dict(Composition=pool.index,scenario=name,seed=seed,EFA=efa,support=support,index=I,reference_selected=selected)))
  return I,selected
 efa0=pool.EFA_raw.to_numpy()
 for name in ['A_original','B_chemistry_excluded','C_source_excluded']:score(name,'deployed',efa0,supports[name].to_numpy())
 for arm in ['A','B']:
  arrays=[]
  for seed in seeds:
   root=R/'04_hec5_only_gnn/task2'/f'{arm}_{seed}'
   freeze=json.loads((root/'frozen.json').read_text())
   for n,h in freeze['sha256'].items():assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h
   efa=pd.read_csv(root/'predictions_3301.csv',float_precision='round_trip').set_index('Composition').loc[pool.index,'gnn'].to_numpy()
   arrays.append(efa)
   score('HEC5_only_control' if arm=='A' else 'D_GNN_excluded',seed,efa,supports.A_original.to_numpy())
   if arm=='B':score('E_combined',seed,efa,supports.B_chemistry_excluded.to_numpy())
  ave=np.mean(arrays,axis=0)
  score('HEC5_only_control' if arm=='A' else 'D_GNN_excluded','ensemble',ave,supports.A_original.to_numpy())
  if arm=='B':score('E_combined','ensemble',ave,supports.B_chemistry_excluded.to_numpy())
 # Each literature chemistry uses its own excluded-phase calibration and, if supervised overlap existed, an excluded fresh GNN.
 cross=[]
 literature=rec[~rec.this_work].copy()
 for c in literature.Composition.unique():
  col='F_exclude_'+c
  for seed in [11,23,42]:
   if c in ['(CrNbTaTiZr)C5','(CrHfNbTaZr)C5']:
    path=D/'crossfit_gnn'/f'{c}_{seed}'
    lock=json.loads((path/'frozen.json').read_text())
    for n,h in lock['sha256'].items():assert hashlib.sha256((path/n).read_bytes()).hexdigest()==h
    e=pd.read_csv(path/'predictions_3301.csv',float_precision='round_trip').set_index('Composition').loc[pool.index,'gnn'].to_numpy()
   else:
    # Same fixed HEC5-only control, because this higher-order chemistry has no HEC5 EFA training overlap.
    path=R/'04_hec5_only_gnn/task2'/f'A_{seed}'
    e=pd.read_csv(path/'predictions_3301.csv',float_precision='round_trip').set_index('Composition').loc[pool.index,'gnn'].to_numpy()
   ind,_=screen(supports[col].to_numpy(),e,pool.n_metals.to_numpy());ix=pool.index.get_loc(c)
   cross.append(dict(Composition=c,seed=seed,EFA=e[ix],support=supports.at[c,col],index=ind[ix]))
 cross=pd.DataFrame(cross);cross.to_csv(D/'F_crossfit_literature_predictions.csv',index=False)
 joined=literature.merge(cross.groupby('Composition')[['EFA','support','index']].mean().reset_index(),on='Composition')
 joined.to_csv(D/'F_crossfit_literature_records.csv',index=False)
 for method,key in [('joint','index'),('raw_EFA','EFA')]:
  results.append(dict(scenario='F_crossfit',seed='three-seed ensemble',cohort='literature',method=method,n=len(joined),unique_chemistries=joined.Composition.nunique(),rho=spearmanr(joined[key],joined.r_min).statistic,tau=kendalltau(joined[key],joined.r_min).statistic))
 pd.DataFrame(results).to_csv(D/'all_scenario_associations.csv',index=False)
 pd.concat(candidates).to_csv(D/'gnn_scenario_candidate_scores.csv.gz',index=False)
 print(pd.DataFrame(results).query("seed in ['ensemble','deployed','three-seed ensemble'] and method=='joint'").to_string(index=False))
if __name__=='__main__':main()
