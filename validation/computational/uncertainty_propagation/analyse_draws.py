"""Propagate complete-pool MC dropout and report tie-aware selection stability."""
from pathlib import Path
import sys,time,json
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr,kendalltau
from numba import njit
R=Path(__file__).resolve().parents[1];OUT=R/'06_uncertainty_propagation'
SRC=R/'reproducibility/source_data/Supplementary_Data_1'
sys.path.insert(0,str(R/'02_candidate_pool_sensitivity'))
from run_pool_analysis import all_counts,rankfrac,CUTS
@njit(cache=True)
def calc_draws(b,draws):
 n=draws.shape[1];k=draws.shape[0]
 out=np.empty((k,n,9),np.float32)
 qb=rankfrac(b);fb=np.zeros(n)
 for i in range(n):
  for c in CUTS:
   if qb[i]<=c:fb[i]+=1/40
 for d in range(k):
  e=np.round(draws[d],8);qe=rankfrac(e)
  seq=all_counts(b,e);rev=all_counts(e,b);own=np.zeros(n);matched=np.zeros(n)
  budget_hist=np.zeros(n+1)
  for alpha in CUTS:
   kept=np.where(qb<=alpha)[0]
   if len(kept)==0:continue
   local=rankfrac(e[kept])
   for eta in CUTS:budget_hist[np.sum(local<=eta)]+=1
  pc=np.cumsum(budget_hist);pw=np.cumsum(budget_hist*np.arange(n+1))
  sorted_e=np.sort(e)
  for i in range(n):
   above=n-np.searchsorted(sorted_e,e[i],side='right')
   tied=np.searchsorted(sorted_e,e[i],side='right')-np.searchsorted(sorted_e,e[i],side='left')
   end=above+tied
   matched[i]=((pw[end]-pw[above]-above*(pc[end]-pc[above]))/tied+pc[n]-pc[end])/1600
  for i in range(n):
   for cut in CUTS:
    if qe[i]<=cut:own[i]+=1/40
   out[d,i,0]=e[i];out[d,i,1]=(seq[i]/1600-.075625)/.924375
   out[d,i,2]=(rev[i]/1600-.075625)/.924375
   out[d,i,3]=(fb[i]*own[i]-.075625)/.924375
   out[d,i,4]=matched[i]
   out[d,i,5]=(2-qb[i]-qe[i])/2
   out[d,i,6]=min(1-qb[i],1-qe[i]);out[d,i,7]=own[i];out[d,i,8]=np.sqrt((1-qb[i])*(1-qe[i]))
 return out
def weights(score,k):
 above=rankdata(-score,axis=1,method='min')-1
 ties=rankdata(-score,axis=1,method='max')-above
 return np.clip((k-above)/ties,0,1)
def main():
 start=time.perf_counter()
 pool=pd.read_csv(SRC/'screening/frozen_scores_3301.csv',float_precision='round_trip')
 files=[OUT/f'draws_seed_{s}.npy' for s in [11,23,42,71,101]]
 assert all(p.exists() and p.with_suffix('.json').exists() for p in files)
 efa=np.concatenate([np.load(p,mmap_mode='r') for p in files])
 assert efa.shape[0]==5000
 columns=pd.read_csv(OUT/'draw_columns.csv');assert list(columns.Composition[:3301])==list(pool.Composition)
 names=['EFA','joint','reverse','intersection','matched_EFA','arithmetic','minimum','own_EFA','geometric']
 summaries=[];stability=[];sweepstats=[];focus=[]
 records=pd.read_csv(SRC/'screening/retention_records.csv')
 for order,g in pool.groupby('n_metals',sort=True):
  ix=g.index.to_numpy();b=g.B_raw.to_numpy()
  path=OUT/f'scores_order{int(order)}.npy'
  if path.exists():scores=np.load(path,mmap_mode='r')
  else:
   scores=calc_draws(b,efa[:,ix])
   np.save(path,scores)
  deterministic=calc_draws(b,g.EFA_raw.to_numpy()[None,:])[0]
  np.testing.assert_allclose(deterministic[:,1],g.sequential_index,rtol=0,atol=1e-7)
  # Optimized vs original counts on three predeclared full-pool sweeps.
  for draw in [0,77,2024]:
   for j in range(min(3,len(g))):
    sys.path.insert(0,str(SRC/'analyses'))
    from common import target_frequency
    np.testing.assert_allclose(scores[draw,j,1],target_frequency(b,efa[draw,ix],j),atol=1e-7,rtol=0)
  for m,name in enumerate(names):
   v=np.array(scores[:,:,m],dtype=float);ranks=rankdata(-v,axis=1)
   orig=deterministic[:,m][None,:]
   rr=rankdata(-orig,axis=1)
   sd=ranks.std(1);baseline_sd=rr.std()
   correlations=np.sum((ranks-ranks.mean(1)[:,None])*(rr-rr.mean()),axis=1)/(len(g)*sd*baseline_sd) if baseline_sd>0 else np.full(5000,np.nan)
   kt=np.array([kendalltau(orig[0],v[d]).statistic for d in range(0,5000,10)])
   signs=[]
   # Fixed candidate pairs estimate order-reversal frequency without quadratic output.
   pp=np.random.default_rng(20261221+int(order)).integers(0,len(g),size=(min(1000,len(g)*(len(g)-1)),2))
   pp=pp[pp[:,0]!=pp[:,1]];direction=np.sign(orig[0,pp[:,0]]-orig[0,pp[:,1]])
   active=direction!=0
   drawsign=np.sign(v[:,pp[active,0]]-v[:,pp[active,1]]) if active.any() else np.empty((0,0))
   reversal=np.mean(drawsign==-direction[active]) if active.any() else np.nan
   predties=np.mean(drawsign==0) if active.any() else np.nan
   concordance=np.mean((drawsign*direction[active]+1)/2) if active.any() else np.nan
   summaries_m=pool.loc[ix,['Composition','n_metals']].copy();summaries_m['method']=name
   for col,values in [('mean',v.mean(0)),('median',np.median(v,axis=0)),('sd',v.std(0,ddof=1)),('p05',np.quantile(v,.05,axis=0)),('p95',np.quantile(v,.95,axis=0)),('rank_mean',ranks.mean(0)),('rank_median',np.median(ranks,axis=0)),('rank_sd',ranks.std(0,ddof=1))]:summaries_m[col]=values
   for fraction in [.05,.1,.2]:
    k=max(1,int(np.ceil(fraction*len(g))));w=weights(v,k);w0=weights(orig,k)
    summaries_m[f'top{int(fraction*100)}_frequency']=w.mean(0)
    intersection=np.minimum(w,w0).sum(1);union=np.maximum(w,w0).sum(1)
    turnover=np.abs(w-w0).sum(1)/(2*k)
    pmem=w.mean(0);p0=np.clip(pmem,1e-12,1-1e-12)
    entropy=float((-p0*np.log2(p0)-(1-p0)*np.log2(1-p0)).mean())
    entry=dict(order=int(order),method=name,fraction=fraction,draws=5000,matched_k=k,median_fractional_Jaccard=np.median(intersection/union),p05_fractional_Jaccard=np.quantile(intersection/union,.05),p95_fractional_Jaccard=np.quantile(intersection/union,.95),mean_recovery=np.mean(intersection/k),membership_turnover=turnover.mean(),membership_entropy_bits=entropy,always_selected=int((pmem==1).sum()),always_excluded=int((pmem==0).sum()),mean_boundary_fractional_memberships=np.mean(((w>0)&(w<1)).sum(1)),mean_distinct_scores=np.mean([len(np.unique(x)) for x in v]),median_rank_rho=np.nanmedian(correlations),median_kendall_tau_b_on_500_draws=np.nanmedian(kt),sampled_pair_reversal_fraction=reversal,sampled_pair_prediction_tie_fraction=predties,sampled_pair_half_tie_concordance=concordance,sampled_distinct_pair_slots=len(pp),non_tied_pair_slots=int(active.sum()))
    # consecutive independent draws with fractional allocation at ties
    inter=np.minimum(w[0::2],w[1::2]).sum(1);uni=np.maximum(w[0::2],w[1::2]).sum(1)
    entry['between_draw_median_fractional_Jaccard']=np.median(inter/uni)
    stability.append(entry)
   if name=='joint':
    summaries_m['zero_selection_frequency']=(v<=(-.075625/.924375+1e-7)).mean(0)
    qb=rankfrac(b);selected=np.zeros_like(v,dtype=bool);mask=qb<=.30
    # Fixed operating point recomputed conditional EFA inside the support set.
    if mask.any():selected[:,mask]=(rankdata(-np.round(efa[:,ix][:,mask],8),axis=1)-.5)/mask.sum()<=.50
    summaries_m['reference_selection_frequency']=selected.mean(0)
   summaries.append(summaries_m)
   for draw in range(5000):
    sweepstats.append(dict(order=int(order),method=name,draw=draw,rank_rho=correlations[draw],distinct_scores=len(np.unique(v[draw]))))
  q=pool.loc[ix].Composition.isin(records.Composition).to_numpy()
  for pos in np.flatnonzero(q):
   for draw in range(5000):focus.append(dict(Composition=g.iloc[pos].Composition,draw=draw,EFA=float(scores[draw,pos,0]),joint=float(scores[draw,pos,1])))
  print('propagated order',order,'elapsed',round(time.perf_counter()-start),flush=True)
 pd.concat(summaries).to_csv(OUT/'composition_uncertainty.csv',index=False)
 pd.DataFrame(stability).to_csv(OUT/'method_selection_stability.csv',index=False)
 pd.DataFrame(sweepstats).to_csv(OUT/'draw_rank_stability.csv.gz',index=False)
 pd.DataFrame(focus).to_csv(OUT/'retention_draws.csv.gz',index=False)
 # Original full-pool dropout is one trained checkpoint with five sampling seeds.
 # Compare uncertainty to residuals at separately retained HEC5 and HEC6 evaluation IDs.
 cal=[]
 for cohort,source,label in [('HEC5 holdout','holdout_predictions.csv','EFA'),('HEC6','hec6_predictions.csv','Actual_EFA')]:
  ds=pd.read_csv(SRC/'release_artifacts'/source);q=columns.cohort.eq(cohort).to_numpy();z=efa[:,q]
  target=ds[label].to_numpy()
  deterministic=ds.Finetuned_EFA.to_numpy();err=abs(deterministic-target)
  sigma=z.std(0,ddof=1);lo,hi=np.quantile(z,[.05,.95],axis=0)
  for i in range(len(ds)):cal.append(dict(cohort=cohort,Composition=ds.Composition.iloc[i],target=target[i],deployed=deterministic[i],absolute_error=err[i],dropout_sd=sigma[i],p05=lo[i],p95=hi[i],covered=bool(lo[i]<=target[i]<=hi[i])))
 pd.DataFrame(cal).to_csv(OUT/'uncertainty_error_records.csv',index=False)
 summary=[]
 for cohort,ds in pd.DataFrame(cal).groupby('cohort'):
  summary.append(dict(cohort=cohort,n=len(ds),sd_vs_absolute_error_spearman=spearmanr(ds.dropout_sd,ds.absolute_error).statistic,empirical_90_interval_coverage=ds.covered.mean()))
 pd.DataFrame(summary).to_csv(OUT/'uncertainty_calibration.csv',index=False)
 (OUT/'analysis_runtime.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,sweeps=5000,independently_trained_models=1,sampling_seeds=[11,23,42,71,101])))
if __name__=='__main__':main()
