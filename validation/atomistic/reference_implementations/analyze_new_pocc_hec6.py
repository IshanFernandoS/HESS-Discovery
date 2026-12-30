# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""EFA and model-comparison metrics for the standardized AFLOW-POCC HEC6 ensemble.
"""
from pathlib import Path
import json, pandas as pd, numpy as np
from scipy.stats import pearsonr,spearmanr,kendalltau
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'foundation_efa_validation'; DATA=OUT/'data'; TAB=OUT/'tables'; FIG=OUT/'figures'; TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
def metric(name,y,p):
 y=np.asarray(y,float); p=np.asarray(p,float); return {'model':name,'n':len(y),'MAE':mean_absolute_error(y,p),'RMSE':mean_squared_error(y,p)**.5,'R2':r2_score(y,p),'Pearson_r':pearsonr(y,p).statistic,'Spearman_rho':spearmanr(y,p).statistic,'Kendall_tau':kendalltau(y,p).statistic}
def pairacc(y,p):
 y=np.asarray(y,float); p=np.asarray(p,float); ii=np.triu_indices(len(y),1); dy=y[ii[0]]-y[ii[1]]; dp=p[ii[0]]-p[ii[1]]; keep=(dy!=0)&(dp!=0); return float(np.mean(np.sign(dy[keep])==np.sign(dp[keep]))) if keep.any() else np.nan
def main():
 ref=pd.read_csv(ROOT/'DFT_Calculations/DFT_calculated_EFA_for_HEC6.csv').rename(columns={'Composition':'composition','Actual_EFA':'DFT_EFA'})
 rows=[]
 for model in ['mace','chgnet']:
  p=DATA/f'{model}_hec6_new_pocc.csv'; s=DATA/f'{model}_hec6_new_pocc.json'
  if not p.exists(): continue
  d=pd.read_csv(p); ok=d[d.status.eq('ok')].copy(); ok['energy_per_atom_eV']=pd.to_numeric(ok.energy_per_atom_eV)
  summaries=[]
  for comp,g in ok.groupby('composition'):
   es=g.energy_per_atom_eV.to_numpy(); gs=g.degeneracy.to_numpy(float); hb=(gs*es).sum()/gs.sum(); sig=np.sqrt((gs*(es-hb)**2).sum()/(gs.sum()-1)); summaries.append({'composition':comp,model.upper()+'_EFA':1/sig,'sigma_'+model: sig,'n_configurations':len(g),'degeneracy_sum':gs.sum()})
  sm=pd.DataFrame(summaries); sm.to_csv(DATA/f'{model}_hec6_efa.csv',index=False)
  m=ref.merge(sm,on='composition'); m.to_csv(DATA/f'hec6_{model}_efa_vs_dft.csv',index=False); q=metric(model,m.DFT_EFA,m[f'{model.upper()}_EFA']); q['pairwise_order_accuracy']=pairacc(m.DFT_EFA,m[f'{model.upper()}_EFA']); rows.append(q)
 merged=ref.copy()
 for model in ['mace','chgnet']:
  q=DATA/f'{model}_hec6_efa.csv'
  if q.exists(): merged=merged.merge(pd.read_csv(q),on='composition',how='left')
 gpaths=[ROOT/'validation_outputs/deephec_best_gnn_8_2_64_93_check/hec6_dft_predictions.csv',ROOT/'validation_outputs/stage2_model_139999_consistency_check/hec6_dft_predictions.csv']
 gp=next((x for x in gpaths if x.exists()),None)
 if gp:
  g=pd.read_csv(gp).drop_duplicates('Composition'); g=g.rename(columns={'Composition':'composition','Predicted_EFA':'GNN_EFA'}); merged=merged.merge(g[['composition','GNN_EFA']],on='composition',how='left'); z=merged.dropna(subset=['GNN_EFA']); q=metric('composition-GNN',z.DFT_EFA,z.GNN_EFA); q['pairwise_order_accuracy']=pairacc(z.DFT_EFA,z.GNN_EFA); rows.append(q)
 merged.to_csv(DATA/'hec6_new_pocc_efa_comparison.csv',index=False); pd.DataFrame(rows).to_csv(TAB/'hec6_new_pocc_model_metrics.csv',index=False); (TAB/'hec6_new_pocc_metrics.json').write_text(json.dumps({'metrics':rows,'note':'New standardized AFLOW-POCC topology-transfer ensemble; not configuration-identical to the reference DFT configurations.'},indent=2),encoding='utf-8'); print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': main()
