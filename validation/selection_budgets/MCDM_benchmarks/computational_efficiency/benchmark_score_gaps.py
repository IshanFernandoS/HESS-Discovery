"""Refresh the cheap distance kernels with their gap construction included."""
from benchmark_methods import *
def main():
 path=M/'10_computational_efficiency/method_timings.csv';out=pd.read_csv(path);s=pd.read_csv(R/'01_screening_methods/candidate_scores.csv')
 for n,g in s.groupby('n_metals'):
  x=g[['Basin percentile','EFA percentile']].to_numpy()
  for name,fn in kernels(x).items():
   if not(name in ['Chebyshev','Augmented Chebyshev'] or name.startswith('Compromise L')):continue
   fn();t=[]
   for _ in range(5):
    begin=time.perf_counter();fn();t.append(time.perf_counter()-begin)
   rss0=psutil.Process().memory_info().rss;tracemalloc.start();fn();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();rss1=psutil.Process().memory_info().rss
   ix=(out.order==n)&(out.method==name)
   updates={'median_seconds':np.median(t),'min_seconds':min(t),'max_seconds':max(t),'p05_seconds':np.quantile(t,.05),'p95_seconds':np.quantile(t,.95),'python_numpy_traced_peak_bytes':peak,'process_RSS_before':rss0,'process_RSS_after':rss1}
   for k,v in updates.items():out.loc[ix,k]=v
 out.to_csv(path,index=False);out.groupby('method').agg(total_3301_sum_order_medians_seconds=('median_seconds','sum'),maximum_traced_peak_bytes=('python_numpy_traced_peak_bytes','max')).reset_index().to_csv(M/'10_computational_efficiency/full3301_decision_overhead.csv',index=False)
 print('Distance-kernel timing includes gap construction')
if __name__=='__main__':main()
