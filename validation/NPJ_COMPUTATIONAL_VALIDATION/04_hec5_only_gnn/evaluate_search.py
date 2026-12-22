"""Read HEC6 targets only after the HEC5 model-development freeze."""
from pathlib import Path
import hashlib,json
import pandas as pd,numpy as np
from scipy.stats import spearmanr,kendalltau,rankdata
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R/'search'
def topweights(v,k):
 above=rankdata(-np.asarray(v),method='min')-1
 tied=rankdata(-np.asarray(v),method='max')-above
 return np.clip((k-above)/tied,0,1)
def recovered(target,pred,k):
 w=topweights(pred,k)
 return float(w[np.argsort(-np.asarray(target))[:k]].sum())
def main():
 freeze=json.loads((D/'FROZEN.json').read_text())
 for name,h in freeze.items():assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h
 targets=pd.read_csv(R/'HEC_next_runs/inputs/hec6_validation_targets.csv').set_index('Composition').Actual_EFA
 pool=pd.read_csv(R/'HEC_next_runs/inputs/frozen_scores_3301.csv',float_precision='round_trip').set_index('Composition')
 preds={};rows=[];resids=[];predicted=[]
 for seed in [11,23,42]:preds[f'HEC5-selected GNN seed {seed}']=pd.read_csv(D/f'predictions_{seed}.csv').set_index('Composition').prediction
 preds['HEC5-selected GNN ensemble']=pd.concat([preds[k] for k in preds],axis=1).mean(axis=1)
 baselines=pd.read_csv(D/'baseline_pool_predictions.csv').set_index('Composition')
 for c in baselines.columns:
  if c!='n_metals':preds[c]=baselines[c]
 preds['deployed']=pool.EFA_raw
 for name,v in preds.items():
  p=v.loc[targets.index];t=targets
  diff=t.to_numpy()[:,None]-t.to_numpy()[None,:];dp=p.to_numpy()[:,None]-p.to_numpy()[None,:];upper=np.triu(np.ones((22,22),bool),1)
  num=(np.sign(diff[upper]*dp[upper])+1)/2;correct=int((num==1).sum());wrong=int((num==0).sum());ties=int((num==.5).sum())
  row=dict(model=name,n=22,MAE=mean_absolute_error(t,p),RMSE=np.sqrt(mean_squared_error(t,p)),R2=r2_score(t,p),spearman=spearmanr(t,p).statistic,kendall_tau_b=kendalltau(t,p).statistic,concordance=num.mean(),correct=correct,incorrect=wrong,tied=ties,top3_recovered=recovered(t,p,3),top5_recovered=recovered(t,p,5))
  rows.append(row)
  for c in targets.index:resids.append(dict(model=name,Composition=c,target=t[c],prediction=p[c],residual=p[c]-t[c]))
  for n,g in pool.groupby('n_metals'):
   x=v.loc[g.index];q=pool.loc[g.index,'EFA_raw'];k=max(1,int(np.ceil(.1*len(g))))
   a=topweights(x,k);b=topweights(q,k)
   predicted.append(dict(model=name,order=n,n=len(g),rank_rho=spearmanr(x,q).statistic,mean_difference=(x-q).mean(),MAE_to_deployed=np.abs(x-q).mean(),top10_Jaccard=np.minimum(a,b).sum()/np.maximum(a,b).sum()))
 pd.DataFrame(rows).to_csv(D/'hec6_metrics.csv',index=False);pd.DataFrame(resids).to_csv(D/'hec6_residuals.csv',index=False)
 pd.DataFrame(predicted).to_csv(D/'higher_order_changes.csv',index=False)
 # Paired reference-chemistry bootstrap, descriptive with n=22.
 rng=np.random.default_rng(20261221);draws=rng.integers(0,22,(10000,22))
 gnn=preds['HEC5-selected GNN ensemble'].loc[targets.index].to_numpy()
 comparison=[]
 for name,v in preds.items():
  delta=abs(gnn-targets.to_numpy())-abs(v.loc[targets.index].to_numpy()-targets.to_numpy())
  dist=delta[draws].mean(1)
  comparison.append(dict(comparator=name,n=22,mean_delta_MAE=delta.mean(),p025=np.quantile(dist,.025),median=np.median(dist),p975=np.quantile(dist,.975),bootstrap_unit='HEC6 chemistry; retrospective reference set; no training variation'))
 pd.DataFrame(comparison).to_csv(D/'paired_reference_bootstrap.csv',index=False)
 data=pd.DataFrame(rows);chosen=['HEC5-selected GNN ensemble','deployed','ridge','forest','extra_trees','boosting','mlp','svr','mean']
 fig,ax=plt.subplots(figsize=(7.1,3.6),layout='constrained')
 g=data.set_index('model').loc[chosen];ax.barh(np.arange(len(g)),g.MAE,color=['#21918c' if n=='HEC5-selected GNN ensemble' else '#3b528b' for n in g.index])
 ax.set_yticks(np.arange(len(g)),g.index,fontsize=8);ax.invert_yaxis();ax.set_xlabel('HEC6 MAE ((eV atom⁻¹)⁻¹)');ax.set_xlim(left=0);ax.xaxis.grid(True,color='.9');ax.set_axisbelow(True)
 for ext in ['svg','pdf','png']:fig.savefig(R.parent/'figures'/f'transfer_model_comparison.{ext}',dpi=600)
 plt.close(fig);data.to_csv(R.parent/'figures/transfer_model_comparison_source.csv',index=False)
 print(data.round(4).to_string(index=False))
if __name__=='__main__':main()
