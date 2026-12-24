"""Benchmark the HEC5-only CV-selected architecture once its frozen checkpoint exists."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,statistics,hashlib,sys
import torch,pandas as pd,numpy as np,joblib
from torch_geometric.data import Batch
from threadpoolctl import threadpool_limits
from benchmark_efficiency import H,POOL,graphs,predict,screen,support,D
from search_hec5 import Encoder,scale_graphs

def main():
 torch.set_num_threads(1);S=H/'search';c=json.loads((S/'selected_config.json').read_text());weights=S/'selected_11.pt';sc=joblib.load(S/'scaler_11.joblib')
 model=Encoder(c);model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));model.eval()
 gs=graphs();scaled=scale_graphs(gs,sc);bs=[Batch.from_data_list(scaled[i:i+64]) for i in range(0,len(scaled),64)]
 rows=[]
 def measure(name,fn):
  fn()
  for r in range(5):
   t=time.perf_counter();fn();rows.append(dict(component=name,repeat=r,seconds=time.perf_counter()-t,model='HEC5_CV_selected_seed11',compositions=3301))
 measure('node_feature_scaling',lambda:scale_graphs(gs,sc))
 measure('full_pool_forward',lambda:predict(model,bs))
 geometry=joblib.load(D/'release_artifacts/basin_geometry.joblib');data=pd.read_csv(D/'release_artifacts/basin_inputs.csv')
 def pipeline():
  gg=scale_graphs(graphs(),sc);b=[Batch.from_data_list(gg[i:i+64]) for i in range(0,len(gg),64)];efa=predict(model,b);B=support(geometry,data);return screen(B,efa)
 measure('full_graphs_inference_support_screen',pipeline)
 pd.DataFrame(rows).to_csv(H/'benchmark_search_repeats.csv',index=False)
 pd.DataFrame(rows).groupby(['component','model']).seconds.agg(['median','min','max','std']).reset_index().to_csv(H/'benchmark_search_summary.csv',index=False)
 (H/'benchmark_search_parameters.json').write_text(json.dumps(dict(config=c,parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),device='CPU',threads=1,repeats=5),indent=2))
 print('Selected-architecture CPU benchmark complete')
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
