"""Single-thread decision-rule timings. Common descriptor/GNN inference excluded."""
from pathlib import Path
import os,sys,time,json,platform,statistics,tracemalloc
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,scipy
from scipy.stats import rankdata
import psutil
M=Path(__file__).resolve().parents[1];R=M.parent
sys.path.insert(0,str(M/'01_method_implementation'))
from mcdm import topsis,vikor_components,generalized_mean,pareto,lexicographic,hypervolume_contributions,choose_set
def qr(v):return (rankdata(-np.round(v,8))-.5)/len(v)
def seq(x):
 z=np.zeros(len(x));qb=qr(x[:,0]);cuts=np.linspace(.05,.5,40)
 for a in cuts:
  ids=np.flatnonzero(qb<=a)
  if len(ids):z[ids]+=(qr(x[ids,1])[:,None]<=cuts).sum(1)
 return (z/1600-.075625)/.924375
def kernels(x):
 result={'Joint index 40x40':lambda:seq(x),'Midrank sorting':lambda:rankdata(-np.round(x[:,0],8)),'WSM':lambda:x.mean(1),'WPM':lambda:generalized_mean(x,0),'TOPSIS vector':lambda:topsis(x),'TOPSIS fixed':lambda:topsis(x,fixed=True),'VIKOR':lambda:-vikor_components(x)['Q'],'Chebyshev':lambda:-(.5*(1-x)).max(1),'Augmented Chebyshev':lambda:-((.5*(1-x)).max(1)+1e-4*(.5*(1-x)).sum(1)),'Pareto sorting + crowding':lambda:pareto(x),'Lex B-first':lambda:lexicographic(x),'Rank product':lambda:-np.prod(1-x,axis=1),'Borda':lambda:x.mean(1),'Individual HV contribution':lambda:hypervolume_contributions(x),'HV greedy k10pct':lambda:choose_set(x,max(1,int(np.ceil(.1*len(x)))),'HV greedy',exact=False),'HV environmental k10pct':lambda:choose_set(x,max(1,int(np.ceil(.1*len(x)))),'HV environmental',exact=False)}
 for p in [1,2,3,5,10]:result['Compromise L'+str(p)]=lambda p=p:-(np.sum((.5*(1-x))**p,axis=1)**(1/p))
 for r in [-5,-2,-1,0,1,2,5]:result['Generalized mean r='+str(r)]=lambda r=r:generalized_mean(x,r)
 return result
def main():
 s=pd.read_csv(R/'01_screening_methods/candidate_scores.csv');rows=[]
 for n,g in s.groupby('n_metals'):
  x=g[['Basin percentile','EFA percentile']].to_numpy()
  for name,fn in kernels(x).items():
   fn();reps=3 if name.startswith('HV environmental') else 5;t=[]
   for _ in range(reps):
    start=time.perf_counter();fn();t.append(time.perf_counter()-start)
   rss0=psutil.Process().memory_info().rss;tracemalloc.start();fn();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();rss1=psutil.Process().memory_info().rss
   rows.append(dict(order=int(n),N=len(g),method=name,warmup=1,repeats=reps,median_seconds=float(np.median(t)),min_seconds=min(t),max_seconds=max(t),p05_seconds=float(np.quantile(t,.05)),p95_seconds=float(np.quantile(t,.95)),python_numpy_traced_peak_bytes=peak,process_RSS_before=rss0,process_RSS_after=rss1))
  print('timed order',int(n),flush=True)
 pd.DataFrame(rows).to_csv(M/'10_computational_efficiency/method_timings.csv',index=False)
 d=pd.DataFrame(rows);total=d.groupby('method').agg(total_3301_sum_order_medians_seconds=('median_seconds','sum'),maximum_traced_peak_bytes=('python_numpy_traced_peak_bytes','max')).reset_index();total.to_csv(M/'10_computational_efficiency/full3301_decision_overhead.csv',index=False)
 (M/'10_computational_efficiency/environment.json').write_text(json.dumps({'date':'2026-12-21','python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'CPU_logical_count':os.cpu_count(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'thread_environment':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},'memory_interpretation':'tracemalloc peak reports tracked allocations for one rule call, including supported NumPy allocations, not total resident/native allocation. RSS is a contextual same-process reading, not method-isolated memory.','timing_interpretation':'Single process, warmup then repeated wall-clock calls. Full3301 time is sum of medians over seven within-order pools. Concurrent system workloads can affect wall time. NumPy vector kernels versus Python Fenwick/direct-set loops are implementation-specific; no model inference timed.'},indent=2))
 print('Efficiency benchmark complete',flush=True)
if __name__=='__main__':main()
