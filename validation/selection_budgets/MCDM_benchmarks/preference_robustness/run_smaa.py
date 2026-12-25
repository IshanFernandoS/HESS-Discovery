"""SMAA-style preference integration with exact linear-weight validation."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
from scipy.stats import rankdata,beta
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'05_weight_sensitivity'))
from preference_common import load,read,masks,choose
METHODS=['WSM','WPM','TOPSIS_fixed','Chebyshev','Epsilon_B']
DISTS={'Uniform':(1,1),'Beta_2_2':(2,2),'Beta_5_5':(5,5),'Beta_5_2':(5,2),'Beta_2_5':(2,5)}

def matrix(x,w,method):
 a=x[None,:,0];b=x[None,:,1];w=w[:,None]
 if method=='WSM':return w*a+(1-w)*b
 if method=='WPM':return np.exp(w*np.log(a)+(1-w)*np.log(b))
 if method=='Chebyshev':return -np.maximum(w*(1-a),(1-w)*(1-b))
 if method=='Epsilon_B':return (a>=w).astype(float)+b/2
 pos=np.sqrt((w*(1-a))**2+((1-w)*(1-b))**2);neg=np.sqrt((w*a)**2+((1-w)*b)**2)
 return np.divide(neg,pos+neg,out=np.full_like(pos,.5),where=(pos+neg)>0)

def exact_linear(x,ab):
 a,b=ab;inter=x[:,1];slope=x[:,0]-x[:,1]
 delta_a=inter[None,:]-inter[:,None];delta_b=slope[None,:]-slope[:,None]
 root=np.divide(-delta_a,delta_b,out=np.zeros_like(delta_a),where=delta_b!=0);cdf=beta.cdf(np.clip(root,0,1),a,b)
 prob=np.where(delta_b>0,1-cdf,np.where(delta_b<0,cdf,np.where(delta_a>0,1.,np.where(delta_a<0,0.,.5))))
 np.fill_diagonal(prob,0);er=1+prob.sum(1)
 # Intersection of linear inequalities for a globally leading composition.
 low=np.zeros(len(x));high=np.ones(len(x));multiplicity=np.zeros(len(x),int)
 for i in range(len(x)):
  sl=slope[i]-slope;rhs=inter-inter[i]
  lower=np.divide(rhs,sl,out=np.zeros_like(sl),where=sl!=0)
  low[i]=max(0,float(np.max(lower[sl>0])) if np.any(sl>0) else 0)
  high[i]=min(1,float(np.min(lower[sl<0])) if np.any(sl<0) else 1)
  if np.any((sl==0)&(rhs>0)):high[i]=-1
  multiplicity[i]=np.sum((sl==0)&(rhs==0))
 hi=np.clip(high,0,1);lo=np.clip(low,0,1);p=np.where(hi>lo,(beta.cdf(hi,a,b)-beta.cdf(lo,a,b))/multiplicity,0)
 moment=a/(a+b)*(beta.cdf(hi,a+1,b)-beta.cdf(lo,a+1,b))/multiplicity
 central=np.divide(moment,p,out=np.full(len(x),np.nan),where=p>0)
 return er,p,central

def weighted_quantile(value,prob,q):
 order=np.argsort(value);v=value[order];p=prob[order];return float(v[min(np.searchsorted(np.cumsum(p),q,side='left'),len(v)-1)])
def tail_mean(v,p,tail):
 order=np.argsort(v)[::-1];v=v[order];p=p[order];before=np.r_[0,np.cumsum(p)[:-1]];weight=np.clip(tail-before,0,p)
 return float(v@weight/tail)

def shortlists(value,frame,distribution,method):
 # Group weak orders, preserving uniform ties within every actually selected subset.
 patterns=rankdata(-value,axis=1,method='average');unique,counts=np.unique(patterns,axis=0,return_counts=True)
 y=frame[['r_min','N_eff_over_n']].to_numpy();out=[]
 for k in range(1,len(frame)+1):
  v=[];p=[];ids=[]
  for pattern,count in zip(unique,counts):
   z=choose(masks(len(frame),k),-pattern);v.extend(z@y/k);p.extend(np.full(len(z),count/len(patterns)/len(z)));ids.extend(z)
  v=np.asarray(v);p=np.asarray(p);ids=np.asarray(ids);assert np.isclose(p.sum(),1)
  best=np.sort(y,axis=0)[-k:].mean(0)
  for j,endpoint in enumerate(['retention','evenness']):
   observed=v[:,j];reg=best[j]-observed
   out.append(dict(distribution=distribution,method=method,k=k,endpoint=endpoint,expected_mean=float(p@observed),median_mean=weighted_quantile(observed,p,.5),p05_mean=weighted_quantile(observed,p,.05),p95_mean=weighted_quantile(observed,p,.95),oracle_mean=float(best[j]),expected_regret=float(p@reg),median_regret=weighted_quantile(reg,p,.5),p95_regret=weighted_quantile(reg,p,.95),worst_observed_regret=float(reg.max()),CVaR90_regret=tail_mean(reg,p,.10),CVaR95_regret=tail_mean(reg,p,.05),probability_zero_regret=float(p@np.isclose(reg,0,rtol=0,atol=1e-12)),probability_best_composition=float(p@(ids[:,int(np.argmax(y[:,j]))]>0)),unique_preference_orders=len(unique)))
 return out

def main():
 start=time.monotonic();full,raw,P,frame,focus=load();rng=np.random.default_rng(20261221)
 draws={name:rng.beta(a,b,size=10000) for name,(a,b) in DISTS.items()}
 pd.DataFrame(draws).to_csv(H/'preference_draws.csv',index=False)
 acc=[];perf=[];validation=[];integrated=[];focus_exact=[]
 bins=H/'rank_acceptability';bins.mkdir(exist_ok=True)
 for name,ab in DISTS.items():
  w=draws[name];focused={method:np.full((len(w),len(frame)),np.nan) for method in METHODS}
  for order,g in full.groupby('n_metals'):
   x=P[g.index];n=len(g);positions={i:j for j,i in enumerate(g.index)}
   fi=[j for j,i in enumerate(focus) if i in positions];fj=[positions[focus[j]] for j in fi]
   exact_er,exact_first,exact_central=exact_linear(x,ab)
   for method in METHODS:
    hist=np.zeros((n,n));num=np.zeros(n);den=np.zeros(n)
    for left in range(0,len(w),200):
     ww=w[left:left+200];val=matrix(x,ww,method)
     rlo=rankdata(-val,axis=1,method='min').astype(int)-1;rhi=rankdata(-val,axis=1,method='max').astype(int)-1
     index=np.broadcast_to(np.arange(n),rlo.shape)*n+rlo
     hist+=np.bincount(index.ravel(),minlength=n*n).reshape(n,n)
     tied=rhi>rlo
     if tied.any():
      hist-=np.bincount(index[tied],minlength=n*n).reshape(n,n)
      width=rhi-rlo+1
      for offset in range(int(width.max())):
       active=tied&(width>offset)
       if active.any():hist+=np.bincount((index+offset)[active],weights=(1/width)[active],minlength=n*n).reshape(n,n)
     first=np.where(rlo==0,1/(rhi-rlo+1),0)
     num+=(first*ww[:,None]).sum(0);den+=first.sum(0)
     if fi:focused[method][left:left+len(ww),fi]=val[:,fj]
    hist/=len(w);np.testing.assert_allclose(hist.sum(1),1,atol=1e-12)
    er=hist@np.arange(1,n+1);central=np.divide(num,den,out=np.full(n,np.nan),where=den>0)
    np.savez_compressed(bins/f'{name}_{method}_HEC{int(order)}.npz',probability=hist.astype(np.float32),compositions=full.loc[g.index,'Composition'].to_numpy(dtype=str))
    for j,ii in enumerate(g.index):acc.append(dict(distribution=name,method=method,Composition=full.Composition.iloc[ii],n_metals=order,draws=len(w),expected_rank=er[j],probability_first=hist[j,0],probability_top5=float(hist[j,:max(1,int(np.ceil(.05*n)))].sum()),probability_top10=float(hist[j,:max(1,int(np.ceil(.10*n)))].sum()),probability_top20=float(hist[j,:max(1,int(np.ceil(.20*n)))].sum()),central_basin_weight=central[j]))
    if method=='WSM':
     validation.append(dict(distribution=name,order=order,n=n,mean_abs_expected_rank_MC_error=float(abs(er-exact_er).mean()),max_abs_expected_rank_MC_error=float(abs(er-exact_er).max()),max_abs_first_probability_MC_error=float(abs(hist[:,0]-exact_first).max())))
     for j,ii in enumerate(g.index):focus_exact.append(dict(distribution=name,Composition=full.Composition.iloc[ii],n_metals=order,exact_expected_rank=exact_er[j],exact_first_probability=exact_first[j],exact_central_basin_weight=exact_central[j]))
   print('SMAA',name,int(order),flush=True)
  for method in METHODS:
   assert np.isfinite(focused[method]).all()
   perf.extend(shortlists(focused[method],frame,name,method))
  fixed=np.broadcast_to(full.loc[focus,'Joint index'].to_numpy(),(10000,len(focus)))
  perf.extend(shortlists(fixed,frame,name,'Original joint index'))
 a=pd.DataFrame(acc);a.to_csv(H/'rank_acceptability.csv',index=False);pd.DataFrame(perf).to_csv(H/'experimental_preference_performance.csv',index=False);pd.DataFrame(validation).to_csv(H/'linear_MC_validation.csv',index=False);pd.DataFrame(focus_exact).to_csv(H/'linear_exact_expected_ranks.csv',index=False)
 # Exact measured-cohort WSM rank acceptability from all pair crossing weights.
 x=P[focus];sl=x[:,0]-x[:,1];inter=x[:,1];cross=[0.,1.]
 for i in range(len(x)):
  for j in range(i):
   if sl[i]!=sl[j]:
    c=(inter[j]-inter[i])/(sl[i]-sl[j])
    if 0<c<1:cross.append(c)
 cut=np.unique(cross);out=[]
 for name,(aa,bb) in DISTS.items():
  probs=np.zeros((len(x),len(x)));moment=np.zeros(len(x))
  for lo,hi in zip(cut[:-1],cut[1:]):
   mass=beta.cdf(hi,aa,bb)-beta.cdf(lo,aa,bb);v=inter+sl*(lo+hi)/2
   low=rankdata(-v,method='min').astype(int)-1;high=rankdata(-v,method='max').astype(int)-1
   for i in range(len(x)):probs[i,low[i]:high[i]+1]+=mass/(high[i]-low[i]+1)
   first=np.where(low==0,1/(high-low+1),0);moment+=first*aa/(aa+bb)*(beta.cdf(hi,aa+1,bb)-beta.cdf(lo,aa+1,bb))
  for i,c in enumerate(frame.Composition):
   for rank,prob in enumerate(probs[i],1):out.append(dict(distribution=name,Composition=c,rank=rank,exact_rank_probability=float(prob),central_weight_if_first=float(moment[i]/probs[i,0]) if probs[i,0]>0 else np.nan))
 pd.DataFrame(out).to_csv(H/'measured_WSM_exact_rank_acceptability.csv',index=False)
 exact_table=pd.DataFrame(out);checked=[]
 for name,w in draws.items():
  val=w[:,None]*x[None,:,0]+(1-w[:,None])*x[None,:,1]
  lo=rankdata(-val,axis=1,method='min').astype(int)-1;hi=rankdata(-val,axis=1,method='max').astype(int)-1
  for i,c in enumerate(frame.Composition):
   prob=np.array([np.mean(((lo[:,i]<=j)&(hi[:,i]>=j))/(hi[:,i]-lo[:,i]+1)) for j in range(len(x))])
   target=exact_table[exact_table.distribution.eq(name)&exact_table.Composition.eq(c)].sort_values('rank').exact_rank_probability.to_numpy()
   checked.append(dict(distribution=name,Composition=c,max_abs_rank_probability_error=float(abs(prob-target).max()),abs_expected_rank_error=float(abs(prob@np.arange(1,len(x)+1)-target@np.arange(1,len(x)+1)))))
 pd.DataFrame(checked).to_csv(H/'measured_linear_MC_validation.csv',index=False)

 (H/'run_manifest.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,draws_per_distribution=10000,distributions=DISTS,seed=20261221,full_pool_candidates=len(full),measured_common_basis=len(frame),methods=METHODS,linear_integration='Exact pairwise Beta CDF expected rank and all-competitor leading-weight intervals for every candidate, plus exact all-pair-crossing measured-cohort rank acceptability.',rank_histogram_storage='float32 normalized probabilities, with float64 accumulation; scores and budget outcomes computed in float64'),indent=2))
 print('SMAA complete',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
