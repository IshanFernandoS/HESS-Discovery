"""Exact boundary-tie expectations for computational objective/chemistry coverage.

No experimental outcome enters any score, budget, or diversity calculation.
"""
from pathlib import Path
from itertools import combinations
import os,sys,re,json,math,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd
from scipy.special import gammaln
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
M=Path(__file__).resolve().parents[1];R=M.parent
sys.path.insert(0,str(M/'01_method_implementation'))
from mcdm import choose_set
FRACTIONS=[.01,.02,.05,.10,.15,.20,.25,.30,.40,.50]
ELEMENTS=['Cr','Hf','Mo','Nb','Re','Sc','Ta','Ti','V','W','Y','Zr']
METHODS=['Joint index','Raw EFA','Basin support','EFA percentile','WSM','WPM','TOPSIS vector','TOPSIS fixed','VIKOR','Chebyshev','Augmented Chebyshev','Compromise L2','Compromise L5','Harmonic','Generalized mean r=-5','Generalized maximum','Rank product','Pareto depth','Pareto crowding','Pareto ideal','Lex B-first','Lex E-first','Reversed sequence','Simultaneous intersection','Hypervolume contribution']
def lgchoose(n,r):
 if r<0 or r>n:return -np.inf
 return gammaln(n+1)-gammaln(r+1)-gammaln(n-r+1)
def allocation(v,k):
 v=np.round(np.asarray(v),8);cut=np.sort(v)[-k];H=v>cut;T=v==cut
 return H,T,k-int(H.sum())
def cover(matrix,H,T,r):
 """Expected number of occupied categories, not a geometric descriptor volume."""
 nh=np.asarray(matrix@H.astype(int)).ravel();nt=np.asarray(matrix@T.astype(int)).ravel();t=int(T.sum())
 miss=np.exp(np.array([lgchoose(t-int(c),r)-lgchoose(t,r) for c in nt]));miss[nh>0]=0
 return float(np.sum(1-miss))
def expected_min(z,H,T,r):
 z=np.asarray(z);high=float(z[H].min()) if H.any() else np.inf
 if r==0:return high
 a=np.sort(z[T]);t=len(a);p=np.array([np.exp(lgchoose(t-j-1,r-1)-lgchoose(t,r)) for j in range(t-r+1)])
 return float(p@np.minimum(a[:len(p)],high))
def metrics(H,T,r,inc,dist,backbone,descbins,objbins,x,front):
 t=int(T.sum());k=int(H.sum()+r);p=r/t if t else 0.;w=H.astype(float)+p*T
 assert np.isclose(w.sum(),k)
 diversity=tv=np.nan
 if k>1:
  num=dist[np.ix_(H,H)].sum()/2+p*dist[np.ix_(H,T)].sum()
  if t>1:num+=r*(r-1)/(t*(t-1))*dist[np.ix_(T,T)].sum()/2
  diversity=float(num/(k*(k-1)/2))
  shared=inc@inc.T;n=int(inc.sum(1)[0]);d=1-shared/n;np.fill_diagonal(d,0)
  tvnum=d[np.ix_(H,H)].sum()/2+p*d[np.ix_(H,T)].sum()
  if t>1:tvnum+=r*(r-1)/(t*(t-1))*d[np.ix_(T,T)].sum()/2
  tv=float(tvnum/(k*(k-1)/2))
 gap=np.abs(x[:,0]-x[:,1]);weak=x.min(1)
 z=dict(boundary_tie_candidates=t,boundary_slots=r,above_boundary=int(H.sum()),expected_pair_Jaccard_diversity=diversity,expected_pair_nominal_total_variation=tv,expected_element_coverage=cover(csr_matrix(inc.T),H,T,r),expected_backbone_nminus1_coverage=cover(backbone,H,T,r),expected_descriptor_bin_coverage=cover(descbins,H,T,r)/descbins.shape[0],expected_objective_bin_coverage=cover(objbins,H,T,r)/objbins.shape[0],Y_fraction=float(w@inc[:,ELEMENTS.index('Y')]/k),Cr_fraction=float(w@inc[:,ELEMENTS.index('Cr')]/k),mean_p_B=float(w@x[:,0]/k),mean_p_E=float(w@x[:,1]/k),mean_weakest_objective=float(w@weak/k),mean_objective_imbalance=float(w@gap/k),expected_min_p_B=expected_min(x[:,0],H,T,r),expected_min_p_E=expected_min(x[:,1],H,T,r),expected_min_weakest_objective=expected_min(weak,H,T,r),front1_recovery=float(w[front==1].sum()/(front==1).sum()))
 for floor in [.25,.5,.6,.7,.8]:
  z['fraction_either_below_'+str(floor)]=float(w@(weak<floor)/k)
  z['fraction_both_atleast_'+str(floor)]=float(w@(weak>=floor)/k)
 for j,e in enumerate(ELEMENTS):z['fraction_'+e]=float(w@inc[:,j]/k)
 return z
def matrices(g,desc):
 sets=[set(re.findall('[A-Z][a-z]?',c.split(')')[0])) for c in g.Composition]
 inc=np.array([[e in s for e in ELEMENTS] for s in sets],int);shared=inc@inc.T;n=int(g.n_metals.iloc[0]);dist=1-shared/(2*n-shared);np.fill_diagonal(dist,0)
 back={}
 for i,s in enumerate(sets):
  for e in sorted(s):back.setdefault(tuple(sorted(s-{e})),[]).append(i)
 rr=[];cc=[]
 for j,ids in enumerate(back.values()):rr.extend([j]*len(ids));cc.extend(ids)
 backbone=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(back),len(g)))
 dd=desc.set_index('Composition').loc[g.Composition,[c for c in desc if c.startswith('norm_')]].to_numpy();rr=[];cc=[]
 for j in range(dd.shape[1]):
  rr.extend((j*10+np.minimum((np.clip(dd[:,j],0,1)*10).astype(int),9)).tolist());cc.extend(range(len(g)))
 descbins=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(dd.shape[1]*10,len(g)))
 x=g[['Basin percentile','EFA percentile']].to_numpy();bins=np.minimum((x*20).astype(int),19);row=bins[:,0]*20+bins[:,1]
 objbins=csr_matrix((np.ones(len(g)),(row,np.arange(len(g)))),shape=(400,len(g)))
 return inc,dist,backbone,descbins,objbins,x
def main():
 start=time.perf_counter();s=pd.read_csv(M/'02_deterministic_rankings/candidate_MCDM_scores.csv',float_precision='round_trip');front=pd.read_csv(M/'03_pareto_analysis/objective_coordinates_and_fronts.csv').set_index('Composition')
 desc=pd.read_csv(R/'00_data_audit/source_data/Supplementary_Data_1/analyses/descriptor_support/inputs/descriptor_inputs.csv');rows=[];pairrows=[];directlog=[]
 for n,g0 in s.groupby('n_metals'):
  g=g0.reset_index(drop=True);N=len(g);inc,dist,backbone,descbins,objbins,x=matrices(g,desc);f=front.loc[g.Composition,'front'].to_numpy();budgets=sorted({max(1,math.ceil(a*N)) for a in FRACTIONS});cache={}
  for method in METHODS+['Random selection']:
   v=np.zeros(N) if method=='Random selection' else g[method].to_numpy()
   for k in budgets:
    H,T,r=allocation(v,k);z=metrics(H,T,r,inc,dist,backbone,descbins,objbins,x,f);rows.append(dict(order=int(n),N=N,k=k,actual_fraction=k/N,method=method,tie_protocol='exact uniform boundary expectations',**z));cache[method,k]=H.astype(float)+(r/T.sum())*T
  # Direct hypervolume sets have budget-specific semantics. One reproducible
  # seeded positive-gain/elimination trajectory is recorded, never a scalar rank.
  for ref in [(0.,0.),(-.05,-.05)]:
   for method in ['HV greedy','HV environmental']:
    result=choose_set(x,max(budgets) if method=='HV greedy' else min(budgets),method,reference=ref,seed=20261221,exact=False)
    directlog.append(dict(order=int(n),method=method,reference=ref,tie_protocol=result['tie_handling'],selection_path=result.get('selection_path'),elimination_order=result.get('elimination_order')))
    for k in budgets:
     H=np.zeros(N,bool);T=np.zeros(N,bool)
     if method=='HV greedy':
      path=result['selection_path'];H[path[:k]]=True
      if len(path)<k:T=~H;r=k-int(H.sum())
      else:r=0
     else:
      H[:]=True;H[np.array(result['elimination_order'][:N-k],int)]=False;r=0
     z=metrics(H,T,r,inc,dist,backbone,descbins,objbins,x,f);label=method+(' ref -0.05' if ref[0]<0 else '')
     rows.append(dict(order=int(n),N=N,k=k,actual_fraction=k/N,method=label,tie_protocol=result['tie_handling'],**z));cache[label,k]=H.astype(float)+(r/T.sum()*T if T.any() else 0)
  for floor in [.5,.6,.7,.8,.9,.95]:
   for method in ['Epsilon EFA','Epsilon basin']:
    first,second=(0,1) if method=='Epsilon EFA' else (1,0);eligible=x[:,first]>=floor;label=method+' floor '+str(floor)
    for k in budgets:
     if eligible.sum()<k:
      rows.append(dict(order=int(n),N=N,k=k,actual_fraction=k/N,method=label,feasible=False,eligible=int(eligible.sum()),tie_protocol='no padding of infeasible set'));continue
     ids=np.flatnonzero(eligible);h,t,r=allocation(x[ids,second],k);H=np.zeros(N,bool);T=H.copy();H[ids[h]]=True;T[ids[t]]=True
     z=metrics(H,T,r,inc,dist,backbone,descbins,objbins,x,f);rows.append(dict(order=int(n),N=N,k=k,actual_fraction=k/N,method=label,feasible=True,eligible=len(ids),tie_protocol='exact uniform boundary expectations',**z));cache[label,k]=H.astype(float)+(r/T.sum())*T
  for k in budgets:
   for method in sorted({m for m,kk in cache if kk==k}):
    w=cache[method,k];base=cache['Joint index',k];inter=np.minimum(w,base).sum()
    pairrows.append(dict(order=int(n),N=N,k=k,method=method,Jaccard_with_joint=inter/np.maximum(w,base).sum(),overlap_with_joint=inter/k,turnover=1-inter/k))
  print('diversity order',int(n),'N',N,flush=True)
 pd.DataFrame(rows).to_csv(M/'09_chemical_diversity/computational_objective_and_diversity.csv',index=False)
 pd.DataFrame(pairrows).to_csv(M/'09_chemical_diversity/shortlist_overlap_with_joint.csv',index=False)
 (M/'09_chemical_diversity/direct_set_tie_trajectories.json').write_text(json.dumps(directlog,indent=2))
 (M/'09_chemical_diversity/runtime.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'n_scalar_methods':len(METHODS),'budgets':FRACTIONS,'direct_tie_seed':20261221},indent=2))
 print('complete',len(rows),'rows',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
