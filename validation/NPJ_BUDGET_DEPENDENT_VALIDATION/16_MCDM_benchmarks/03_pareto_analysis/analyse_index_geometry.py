"""Verify the finite threshold formula and its continuous-threshold analogue."""
from pathlib import Path
import os,sys,json
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
M=Path(__file__).resolve().parents[1];R=M.parent
L,U=.05,.5;F0=.075625
def qr(x):return (rankdata(-np.round(x,8),method='average')-.5)/len(x)
def finite(b,e,n):
 cuts=np.linspace(L,U,n);qb=qr(b);z=np.zeros(len(b))
 for a in cuts:
  ids=np.flatnonzero(qb<=a)
  if len(ids):z[ids]+=(qr(e[ids])[:,None]<=cuts).sum(1)
 return z/n**2
def continuous(b,e):
 qb=qr(b);edges=np.unique(np.r_[L,qb[(qb>L)&(qb<U)],U]);f=np.zeros(len(b))
 for a,c in zip(edges[:-1],edges[1:]):
  ids=np.flatnonzero(qb<=(a+c)/2)
  if len(ids):f[ids]+=(c-a)*np.clip((U-np.maximum(L,qr(e[ids])))/(U-L),0,1)/(U-L)
 return f
def perfect_alignment(b):
 if b<=0:return 1.
 a0=max(L,b/U);a1=min(U,b/L);value=0.
 if a1>a0:value=U*(a1-a0)-b*np.log(a1/a0)
 lo=max(L,b/L)
 if U>lo:value+=(U-lo)*(U-L)
 return max(value,0)/(U-L)**2
def main():
 s=pd.read_csv(R/'01_screening_methods/candidate_scores.csv',float_precision='round_trip');rows=[];summary=[]
 for n,g in s.groupby('n_metals'):
  b=g['Basin support'].to_numpy();e=g['Raw EFA'].to_numpy();fc=continuous(b,e);i=g['Joint index'].to_numpy()
  for grid in [20,40,80,160]:
   f=finite(b,e,grid);normal=(f-F0)/(1-F0)
   if grid==40:np.testing.assert_allclose(normal,i,atol=2e-12,rtol=0)
   summary.append(dict(order=int(n),N=len(g),grid_size=grid,threshold_pairs=grid**2,max_abs_selection_fraction_to_continuous=float(abs(f-fc).max()),mean_abs_selection_fraction_to_continuous=float(abs(f-fc).mean()),spearman_with_original=spearmanr(normal,i).statistic,n_unique_scores=len(np.unique(np.round(normal,8)))))
  for c,a in zip(g.Composition,fc):rows.append(dict(Composition=c,n_metals=int(n),continuous_threshold_fraction=a,continuous_normalized_index=(a-F0)/(1-F0)))
 pd.DataFrame(rows).to_csv(M/'03_pareto_analysis/continuous_threshold_analogue.csv',index=False)
 pd.DataFrame(summary).to_csv(M/'03_pareto_analysis/grid_geometry_diagnostics.csv',index=False)
 t=np.linspace(0,1,1001);analytic=np.array([perfect_alignment(b) for b in t]);a=np.linspace(L,U,200001)
 for b in [.001,.01,.025,.05,.1,.2,.25,.3]:
  numerical=np.trapezoid(np.clip((U-np.maximum(L,b/a))/(U-L),0,1),a)/(U-L)
  np.testing.assert_allclose(perfect_alignment(b),numerical,atol=2e-8,rtol=0)
 pd.DataFrame({'descending_quantile':t,'independent_objectives_fraction':np.clip((U-np.maximum(L,t))/(U-L),0,1)**2,'perfect_positive_alignment_fraction':analytic}).to_csv(M/'03_pareto_analysis/limiting_copula_examples.csv',index=False)
 (M/'03_pareto_analysis/geometry_verification.json').write_text(json.dumps({'finite_40_grid_matches_all_3301':True,'continuous_alpha_integrated_exactly_for_frozen_finite_pool':True,'analytic_perfect_alignment_checked_against_200001_point_quadrature':True,'original_f0':F0,'minimum_index':-F0/(1-F0),'quantization_step':1/1600/(1-F0),'note':'Other grid sizes and continuous thresholds are geometric diagnostics, not replacement scientific scores.'},indent=2))
 print('Index geometry verified for all 3301 candidates',flush=True)
if __name__=='__main__':main()
