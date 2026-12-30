"""Measure screening stages on this machine; loading fitted resources is excluded."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse,importlib.util,time,json,platform,hashlib,sys
import numpy as np,pandas as pd,torch,joblib
from torch_geometric.data import Batch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--repeats',type=int,default=5);a=ap.parse_args();torch.set_num_threads(1)
 D=R/'Supplementary_Data_1';spec=importlib.util.spec_from_file_location('deployed',D/'verify_models.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 pool=pd.read_csv(D/'screening/candidate_pool_scores.csv');feat=pd.read_csv(D/'release_artifacts/element_features.csv',index_col='element');lookup={e:v.to_numpy(np.float32) for e,v in feat.iterrows()}
 model=m.DeployedEncoder();model.load_state_dict(torch.load(D/'release_artifacts/finetuned_checkpoint.pth',map_location='cpu',weights_only=True));model.eval()
 geo=joblib.load(D/'release_artifacts/basin_geometry.joblib');data=pd.read_csv(D/'release_artifacts/basin_inputs.csv');cuts=np.linspace(.05,.5,40)
 def graphs():return [m.graph(c,lookup) for c in pool.Composition]
 def batch(gs):return [Batch.from_data_list(gs[i:i+64]) for i in range(0,len(gs),64)]
 def forward(bs):
  with torch.no_grad():return torch.cat([model(x).view(-1) for x in bs]).numpy()
 def support():
  resp=geo['gmm'].predict_proba(geo['scaler'].transform(data[geo['features']].to_numpy()));y=data.Exp_Phase.to_numpy()
  probabilities=resp@((resp[y==1].sum(0)+1)/(resp[np.isfinite(y)].sum(0)+2));terms=[]
  for col in geo['features']:
   b=pd.qcut(data[col],20,duplicates='drop',labels=False).to_numpy();u=np.unique(b);means=pd.Series([probabilities[b==x].mean() for x in u]).rolling(3,center=True,min_periods=1).mean().to_numpy();terms.append(means[np.searchsorted(u,b)])
  values=np.mean(terms,axis=0).round(8);return pd.Series(values,index=data.Composition).loc[pool.Composition].to_numpy()
 def qr(v):return (rankdata(-np.round(v,8),method='average')-.5)/len(v)
 def sweep(B,E):
  f=np.zeros(len(pool))
  for n,g in pool.groupby('n_metals'):
   ix=g.index.to_numpy();b=qr(B[ix]);e=E[ix]
   for cut in cuts:
    keep=b<=cut
    if keep.any():f[ix[keep]]+=(qr(e[keep])[:,None]<=cuts).sum(1)/1600
  return (f-.075625)/(1-.075625)
 gs=graphs();bs=batch(gs);e=forward(bs);b=support()
 def complete():gg=graphs();bb=batch(gg);ee=forward(bb);return sweep(support(),ee)
 functions={'Graph construction':graphs,'Batch construction':lambda:batch(gs),'GNN inference':lambda:forward(bs),'Filter-1 evaluation':support,'Threshold sweep':lambda:sweep(b,e),'Complete workflow':complete};rows=[]
 for name,fn in functions.items():
  fn()
  for i in range(a.repeats):start=time.perf_counter();fn();rows.append(dict(component=name,repeat=i,seconds=time.perf_counter()-start))
 out=R/'results/timing';out.mkdir(parents=True,exist_ok=True);d=pd.DataFrame(rows);d.to_csv(out/'stage_repeats.csv',index=False);d.groupby('component').seconds.agg(['median','min','max']).to_csv(out/'stage_summary.csv')
 (out/'settings.json').write_text(json.dumps(dict(platform=platform.platform(),processor=platform.processor(),python=sys.version,torch=torch.__version__,threads=1,device='CPU',repeats=a.repeats,warmups_per_component=1,graph_batch_size=64,timing_boundaries='Model/data loading excluded; each stage separately warmed. Complete workflow constructs graphs and batches, infers EFA, evaluates support and sweeps cutoffs.',checkpoint_sha256=hashlib.sha256((D/'release_artifacts/finetuned_checkpoint.pth').read_bytes()).hexdigest()),indent=2))
 print(d.groupby('component').seconds.median())
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
