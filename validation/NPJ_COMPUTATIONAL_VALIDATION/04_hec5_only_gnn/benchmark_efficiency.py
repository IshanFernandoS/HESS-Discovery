"""CPU efficiency checks for the deployed and HEC5-only fixed-architecture GNNs."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,sys,time,platform,statistics,importlib.util,hashlib,argparse,subprocess,re
import numpy as np,pandas as pd,torch,joblib,psutil
from scipy.stats import rankdata
from torch_geometric.data import Batch
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent
D=H.parent/'reproducibility/source_data/Supplementary_Data_1'
if not D.exists():D=H.parent/'05_filter1_benchmarks/inputs/data1'
# The supplied standalone definition is authoritative for the actual forward path.
ref=next((H/'HEC_next_runs/reference').rglob('verify_models.py'))
spec=importlib.util.spec_from_file_location('efficiency_reference',ref);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
POOL=pd.read_csv(D/'screening/candidate_pool_scores.csv',float_precision='round_trip')
ELEMENTS=pd.read_csv(D/'release_artifacts/element_features.csv',index_col='element')
LOOKUP={e:r.to_numpy(np.float32) for e,r in ELEMENTS.iterrows()}
def graphs():return [m.graph(c,LOOKUP) for c in POOL.Composition]
def batches(gs):return [Batch.from_data_list(gs[i:i+64]) for i in range(0,len(gs),64)]
def predict(model,gs):
 with torch.no_grad():return torch.cat([model(b).view(-1) for b in gs]).numpy()
def qr(v):return (rankdata(-np.round(v,8),method='average')-.5)/len(v)
def screen(B,E):
 cuts=np.linspace(.05,.50,40);total=np.zeros(len(E))
 for n,g in POOL.groupby('n_metals'):
  qb=qr(B[g.index]);ee=E[g.index]
  for cut in cuts:
   kept=np.flatnonzero(qb<=cut)
   if len(kept):total[g.index[kept]]+=(qr(ee[kept])[:,None]<=cuts[None,:]).sum(1)
 return (total/1600-.075625)/(1-.075625)
def support(geometry,data):
 R=geometry['gmm'].predict_proba(geometry['scaler'].transform(data[geometry['features']].to_numpy()))
 y=data.Exp_Phase.to_numpy();p=R@((R[y==1].sum(0)+1)/(R[np.isfinite(y)].sum(0)+2));terms=[]
 for feat in geometry['features']:
  b=pd.qcut(data[feat],20,duplicates='drop',labels=False).to_numpy();levels=np.unique(b)
  avg=pd.Series([p[b==k].mean() for k in levels]).rolling(3,center=True,min_periods=1).mean().to_numpy();terms.append(avg[np.searchsorted(levels,b)])
 return np.round(np.mean(terms,axis=0),8)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--repeats',type=int,default=5);args=ap.parse_args()
 torch.set_num_threads(1);process=psutil.Process();rows=[]
 def timing(name,model,fn,n=3301):
  fn()
  for repeat in range(args.repeats):
   t=time.perf_counter();fn();elapsed=time.perf_counter()-t
   rows.append(dict(component=name,model=model,repeat=repeat,seconds=elapsed,compositions=n,compositions_per_second=n/elapsed,torch_threads=1,process_rss_MB=process.memory_info().rss/1e6))
 models={};model_paths={'deployed':D/'release_artifacts/finetuned_checkpoint.pth','HEC5_only_A_seed11':H/'task2/A_11/gnn.pt'}
 for name,path in model_paths.items():
  def load():
   a=m.DeployedEncoder();a.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));return a.eval()
  timing('model_loading',name,load,n=1);models[name]=load()
 timing('graph_construction','shared',graphs)
 gs=graphs();bs=batches(gs);timing('batch_construction','shared',lambda:batches(gs))
 geometry=joblib.load(D/'release_artifacts/basin_geometry.joblib');data=pd.read_csv(D/'release_artifacts/basin_inputs.csv')
 B=support(geometry,data);np.testing.assert_allclose(B,POOL.Basin_score,rtol=0,atol=1e-8)
 timing('filter1_support','shared',lambda:support(geometry,data))
 timing('joint_grid_stored_EFA','deployed',lambda:screen(B,POOL.Predicted_EFA.to_numpy()))
 np.testing.assert_allclose(screen(B,POOL.Predicted_EFA.to_numpy()),POOL.joint_index,rtol=0,atol=2e-12)
 params=[]
 for name,model in models.items():
  timing('batch64_forward',name,lambda:predict(model,[bs[0]]),n=64)
  timing('full_pool_forward',name,lambda:predict(model,bs))
  model.zero_grad(set_to_none=True);model(bs[0]).sum().backward()
  params.append(dict(model=name,registered_parameters=sum(p.numel() for p in model.parameters()),forward_active_parameters=sum(p.numel() for p in model.parameters() if p.grad is not None),checkpoint_sha256=hashlib.sha256(model_paths[name].read_bytes()).hexdigest()))
  model.zero_grad(set_to_none=True)
  def pipeline():
   gg=graphs();e=predict(model,batches(gg));bb=support(geometry,data);return screen(bb,e)
  timing('full_graphs_inference_support_screen',name,pipeline)
 raw=pd.DataFrame(rows);raw.to_csv(H/'benchmark_repeats.csv',index=False)
 summary=raw.groupby(['component','model'],sort=False).agg(median_seconds=('seconds','median'),min_seconds=('seconds','min'),max_seconds=('seconds','max'),sd_seconds=('seconds','std'),median_throughput=('compositions_per_second','median')).reset_index()
 summary.to_csv(H/'benchmark_summary.csv',index=False);pd.DataFrame(params).to_csv(H/'benchmark_parameters.csv',index=False)
 gpu=dict(torch_cuda_available=torch.cuda.is_available(),torch_cuda_build=torch.version.cuda)
 if torch.cuda.is_available():gpu.update(device_name=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0))
 runtime=dict(cpu=platform.processor(),logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),ram_GB=psutil.virtual_memory().total/1e9,python=sys.version,torch=torch.__version__,GPU=gpu,torch_threads=torch.get_num_threads(),repeats=args.repeats,warmup_each_component=1,platform=platform.platform(),timing='Wall time on shared workstation during concurrent analysis. CPU timings use one Torch/BLAS thread. Structure-free GNN input graphs. No DFT resource records available for matched acceleration factors.',process_peak_rss_MB=getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/1e6)
 try:runtime['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,compute_cap','--format=csv,noheader'],text=True).strip()
 except (FileNotFoundError,subprocess.CalledProcessError):runtime['nvidia_smi']='unavailable'
 training=[]
 for f in list(H.glob('train_*.log'))+list((H/'benchmark_log_inputs').glob('train_*.log')):
  for arm,seed,elapsed in re.findall(r'frozen ([AB]) (\d+) ([\d.]+)',f.read_text(encoding='utf8',errors='replace')):training.append(dict(arm=arm,seed=int(seed),wall_seconds=float(elapsed),scope='Both learning-rate trainings, model selection, baselines and pool inference combined',log=f.name))
 if training:pd.DataFrame(training).drop_duplicates(['arm','seed']).to_csv(H/'benchmark_training_times.csv',index=False)
 (H/'benchmark_hardware.json').write_text(json.dumps(runtime,indent=2));print(summary.to_string(index=False));print(json.dumps(runtime,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
 order=['graph_construction','filter1_support','joint_grid_stored_EFA','full_pool_forward','full_graphs_inference_support_screen']
 nice=['Graph construction','Filter-1 support','Joint grid','GNN inference','Complete workflow']
 fig,ax=plt.subplots(figsize=(6.8,2.9),layout='constrained')
 for i,key in enumerate(order):
  q=summary[summary.component.eq(key)]
  for j,r in enumerate(q.itertuples()):
   off=(j-(len(q)-1)/2)*.26;color=plt.get_cmap('viridis')(.12 if r.model=='deployed' else .55)
   ax.barh(i+off,r.median_seconds,height=.24,color=color)
   ax.errorbar(r.median_seconds,i+off,xerr=[[r.median_seconds-r.min_seconds],[r.max_seconds-r.median_seconds]],fmt='none',ecolor='.25',lw=.7,capsize=2)
 ax.set_yticks(range(len(order)),nice);ax.invert_yaxis();ax.set_xlabel('CPU wall time (s), median and observed range over five repeats')
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='.9',lw=.5);ax.set_axisbelow(True)
 from matplotlib.patches import Patch
 ax.legend(handles=[Patch(facecolor=plt.get_cmap('viridis')(.12),label='Deployed GNN'),Patch(facecolor=plt.get_cmap('viridis')(.55),label='HEC5-only GNN/shared stages')],frameon=False,loc='lower right',fontsize=7)
 for ext in ['pdf','svg','png']:fig.savefig(H.parent/'figures'/('efficiency_benchmark.'+ext),dpi=600,bbox_inches='tight')
 plt.close(fig);summary.to_csv(H.parent/'figures/efficiency_plot_data.csv',index=False)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
