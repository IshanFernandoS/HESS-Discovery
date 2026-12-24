"""Predeclared 30-configuration HEC5-only grouped CV and frozen pool predictions."""
from pathlib import Path
import json,sys,time,random,hashlib,argparse
from copy import deepcopy
from types import SimpleNamespace
import numpy as np,pandas as pd,torch,joblib
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from torch import nn
from torch_geometric.nn import GATv2Conv,SAGEConv,GraphNorm,global_mean_pool,GlobalAttention
from torch_geometric.data import Batch
from train_transfer import graph,metals,baseline,P,ROOT
OUT=ROOT/'search';OUT.mkdir(exist_ok=True)
class Encoder(nn.Module):
 def __init__(self,c):
  super().__init__();self.c=c
  dims=[34]+[c['hidden']]*c['layers']
  self.layers=nn.ModuleList([GATv2Conv(dims[i],dims[i+1],heads=c['heads'],edge_dim=1,concat=False,dropout=c['dropout']) if c['kind']=='gat' else SAGEConv(dims[i],dims[i+1]) for i in range(c['layers'])])
  self.norm=nn.ModuleList([GraphNorm(c['hidden']) for _ in self.layers])
  self.pool=GlobalAttention(nn.Linear(c['hidden'],1)) if c['pool']=='attention' else None
  self.readout=nn.Linear(c['hidden'],1)
 def forward(self,d):
  x=d.x[:,:34]
  for conv,norm in zip(self.layers,self.norm):
   x=conv(x,d.edge_index,d.edge_attr) if self.c['kind']=='gat' else conv(x,d.edge_index)
   x=torch.nn.functional.dropout(torch.relu(norm(x,batch=d.batch)),p=self.c['dropout'],training=self.training)
  z=self.pool(x,batch=d.batch) if self.pool is not None else global_mean_pool(x,d.batch)
  return self.readout(z).view(-1)
def tensor_batch(graphs,ids):
 return Batch.from_data_list([graphs[int(i)] for i in ids])
def scale_graphs(graphs,scale):
 result=[]
 for g in graphs:
  z=g.clone();z.x[:,:34]=torch.tensor(scale.transform(z.x[:,:34].numpy()),dtype=torch.float32);result.append(z)
 return result
def fit(c,graphs,y,train,valid,seed):
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 sc=StandardScaler().fit(torch.cat([graphs[i].x[:,:34] for i in train]).numpy())
 gs=scale_graphs(graphs,sc);model=Encoder(c);opt=torch.optim.Adam(model.parameters(),lr=c['lr'],weight_decay=c['wd'])
 val=tensor_batch(gs,valid);trbatch=tensor_batch(gs,train)
 # Fast minibatching of equal-size six-node graphs, preserving the exact native tensors.
 tx=torch.stack([gs[i].x for i in train]);ta=torch.stack([gs[i].edge_attr for i in train]);ty=torch.tensor(y[train],dtype=torch.float32);edge=gs[0].edge_index
 def make(ix):
  n=len(ix)
  return SimpleNamespace(x=tx[ix].reshape(-1,35),edge_attr=ta[ix].reshape(-1,1),edge_index=(edge[:,None,:]+6*torch.arange(n)[None,:,None]).reshape(2,-1),batch=torch.arange(n).repeat_interleave(6))
 best=float('inf');state=None;stale=0;epbest=0
 for epoch in range(1,81):
  model.train()
  for ix in torch.randperm(len(train)).split(c['batch']):
   opt.zero_grad(set_to_none=True);pred=model(make(ix));loss=torch.nn.functional.smooth_l1_loss(pred,ty[ix]);loss.backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
  if epoch%5:continue
  model.eval()
  with torch.no_grad():mae=float(np.abs(model(val).numpy()-y[valid]).mean())
  if mae<best:best=mae;state=deepcopy(model.state_dict());epbest=epoch;stale=0
  else:stale+=1
  if stale>=c['patience']:break
 model.load_state_dict(state);model.eval()
 with torch.no_grad():prediction=model(val).numpy()
 return model,sc,best,epbest,prediction
def main():
 torch.set_num_threads(1)
 feat=pd.read_csv(P/'inputs/element_features.csv',index_col='element')
 lookup={e:r.to_numpy(np.float32) for e,r in feat.iterrows()}
 d=pd.read_csv(P/'inputs/hec5_split.csv');train=d[d.split.eq('HEC5 training')].reset_index(drop=True);hold=d[d.split.ne('HEC5 training')].reset_index(drop=True)
 pool=pd.read_csv(P/'inputs/frozen_scores_3301.csv',usecols=['Composition','n_metals'])
 rng=np.random.default_rng(20261221);configs=[]
 while len(configs)<30:
  c=dict(kind=str(rng.choice(['gat','sage'])),layers=int(rng.choice([1,2,3])),hidden=int(rng.choice([8,16])),heads=int(rng.choice([1,4])),dropout=float(rng.choice([0,.2,.4])),lr=float(rng.choice([.001,.003,.01])),wd=float(rng.choice([0,1e-6,1e-4])),pool=str(rng.choice(['mean','attention'])),batch=int(rng.choice([32,64,128])),patience=int(rng.choice([4,8])))
  if c not in configs:configs.append(c)
 plan=OUT/'search_space.json'
 if plan.exists():assert json.loads(plan.read_text())==configs
 else:plan.write_text(json.dumps(configs,indent=2))
 graphs=[graph(c,lookup) for c in train.Composition];y=train.EFA.to_numpy()
 group=train.Composition.map(lambda c:'-'.join(metals(c))).to_numpy();folds=list(GroupKFold(3).split(train,groups=group))
 results=[]
 for i,c in enumerate(configs):
  for fold,(tr,va) in enumerate(folds):
   path=OUT/f'cv_{i:02d}_{fold}.json'
   if path.exists():row=json.loads(path.read_text())
   else:
    start=time.perf_counter();model,sc,mae,ep,p=fit(c,graphs,y,tr,va,seed=20261221+fold)
    row=dict(config=i,fold=fold,n=len(va),mae=mae,epoch=ep,seconds=time.perf_counter()-start)
    path.write_text(json.dumps(row));print(row,flush=True)
   results.append(row)
 cv=pd.DataFrame(results);cv.to_csv(OUT/'cv_results.csv',index=False)
 score=cv.groupby('config').apply(lambda g:np.average(g.mae,weights=g.n),include_groups=False)
 selected=int(score.idxmin());c=configs[selected];c['selected_config']=selected;c['cv_mae']=float(score.min())
 (OUT/'selected_config.json').write_text(json.dumps(c,indent=2))
 # Three final random initializations, selection only on the original 55 HEC5 holdout.
 allrows=pd.concat([train,hold],ignore_index=True);gs=[graph(c,lookup) for c in allrows.Composition]
 allg=[graph(c,lookup) for c in pool.Composition];records=[]
 for seed in [11,23,42]:
  model,sc,mae,ep,_=fit(c,gs,allrows.EFA.to_numpy(),np.arange(len(train)),np.arange(len(train),len(allrows)),seed)
  torch.save(model.state_dict(),OUT/f'selected_{seed}.pt');joblib.dump(sc,OUT/f'scaler_{seed}.joblib')
  scaled=scale_graphs(allg,sc);pred=[]
  with torch.no_grad():
   for i in range(0,len(scaled),64):pred.extend(model(Batch.from_data_list(scaled[i:i+64])).tolist())
  pool.assign(prediction=pred).to_csv(OUT/f'predictions_{seed}.csv',index=False)
  records.append(dict(seed=seed,holdout_mae=mae,epoch=ep))
 pd.DataFrame(records).to_csv(OUT/'final_hec5_selection.csv',index=False)
 # Non-GNN baselines, training information fixed and HEC5 holdout used only for predefined grids.
 elems=sorted({e for c in train.Composition for e in metals(c)})
 def representations(comp):
  ms=metals(comp);presence=np.array([int(e in ms) for e in elems]);frac=presence/len(ms)
  return np.r_[presence,frac,baseline(comp,lookup)]
 xt=np.stack([representations(c) for c in train.Composition]);xv=np.stack([representations(c) for c in hold.Composition]);xp=np.stack([representations(c) for c in pool.Composition])
 baseline_pred=pool.copy();baseline_pred['mean']=train.EFA.mean();rows=[]
 settings={'ridge':[make_pipeline(StandardScaler(),Ridge(alpha=v)) for v in [1,10,100]],'forest':[RandomForestRegressor(n_estimators=300,max_features=v,min_samples_leaf=2,random_state=42,n_jobs=1) for v in [.5,1.]],'extra_trees':[ExtraTreesRegressor(n_estimators=300,max_features=v,min_samples_leaf=2,random_state=42,n_jobs=1) for v in [.5,1.]],'boosting':[HistGradientBoostingRegressor(max_iter=200,max_leaf_nodes=7,l2_regularization=1,random_state=42)],'mlp':[make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32),alpha=1,solver='lbfgs',max_iter=500,random_state=42))],'svr':[make_pipeline(StandardScaler(),SVR(C=v,kernel='rbf',epsilon=1)) for v in [10,100]]}
 for key,models in settings.items():
  best=None
  for j,m in enumerate(models):
   m.fit(xt,train.EFA);mae=float(np.abs(m.predict(xv)-hold.EFA).mean());rows.append(dict(model=key,configuration=j,holdout_mae=mae))
   if best is None or mae<best[0]:best=(mae,m)
  joblib.dump(best[1],OUT/f'{key}.joblib');baseline_pred[key]=best[1].predict(xp)
 pd.DataFrame(rows).to_csv(OUT/'baseline_hec5_selection.csv',index=False);baseline_pred.to_csv(OUT/'baseline_pool_predictions.csv',index=False)
 files=[f for f in OUT.iterdir() if f.is_file() and f.name!='FROZEN.json']
 (OUT/'FROZEN.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
 print('All model selection and predictions frozen',flush=True)
if __name__=='__main__':main()
