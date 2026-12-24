"""Apply verified MCDM scores and normalization variants to the frozen universe."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr,kendalltau
M=Path(__file__).resolve().parents[1];R=M.parent
sys.path.insert(0,str(M/'01_method_implementation'))
from mcdm import scores,pareto,hypervolume_contributions,choose_set
FRACTIONS=[.01,.02,.05,.1,.15,.2,.25,.3,.4,.5]
def minmax(x):
 out=np.full_like(x,.5,dtype=float)
 np.divide(x-x.min(0),np.ptp(x,axis=0),out=out,where=np.ptp(x,axis=0)!=0)
 return out
def fraction(v,k):
 a=rankdata(-np.round(v,8),method='min')-1;t=rankdata(-np.round(v,8),method='max')-a
 return np.clip((k-a)/t,0,1)
def main():
 s=pd.read_csv(R/'01_screening_methods/candidate_scores.csv',float_precision='round_trip')
 out=s.copy();original=list(s.columns[2:]);frontrows=[];objective=[];variants=[];accept=[]
 source=s[['Basin support','Raw EFA']].to_numpy();globalmm=minmax(source)
 normalmethods=['WSM','TOPSIS vector','TOPSIS fixed','VIKOR']
 for n,g in s.groupby('n_metals'):
  ix=g.index;x=g[['Basin percentile','EFA percentile']].to_numpy()
  z=scores(x)
  for name,v in z.items():out.loc[ix,name]=v
  out.loc[ix,'Hypervolume contribution']=hypervolume_contributions(x)
  info=pareto(x)
  for j,c in enumerate(g.Composition):
   objective.append(dict(Composition=c,n_metals=int(n),p_B=x[j,0],p_E=x[j,1],front=int(info['front'][j]),dominator_count=int(info['dominator_count'][j]),dominated_count=int(info['dominated_count'][j]),crowding=info['crowding'][j],ideal_distance=info['ideal_distance'][j]))
  for depth,count in pd.Series(info['depth']).value_counts().items():frontrows.append(dict(order=int(n),depth=int(depth),n_candidates=int(count),fraction=count/len(g)))
  raw=g[['Basin support','Raw EFA']].to_numpy()
  transforms={'within minmax':minmax(raw),'global minmax':globalmm[ix],'right ECDF':np.column_stack([rankdata(raw[:,j],method='max')/len(g) for j in range(2)])}
  for label,y in transforms.items():
   values=scores(y,include_pareto=False)
   for name in normalmethods:out.loc[ix,name+' ['+label+']']=values[name]
   for name,v in values.items():
    for c,a in zip(g.Composition,v):variants.append(dict(Composition=c,n_metals=int(n),normalization=label,method=name,score=a))
  # Mid-distribution ECDF is algebraically identical to favourable midrank.
  mid=np.column_stack([(rankdata(np.round(raw[:,j],8),method='average')-.5)/len(g) for j in range(2)])
  np.testing.assert_allclose(mid,x,rtol=0,atol=1e-12)
  print('scored',int(n),len(g),flush=True)
 out.to_csv(M/'02_deterministic_rankings/candidate_MCDM_scores.csv',index=False,float_format='%.17g')
 pd.DataFrame(objective).to_csv(M/'03_pareto_analysis/objective_coordinates_and_fronts.csv',index=False)
 pd.DataFrame(frontrows).to_csv(M/'03_pareto_analysis/front_sizes.csv',index=False)
 pd.DataFrame(variants).to_csv(M/'02_deterministic_rankings/normalization_variants.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 # Distribution and within-order dominance audit.
 stat=[];domstats=[];corr=[];top=[];allmethods=list(out.columns[2:])
 for n,g in out.groupby('n_metals'):
  x=g[['Basin percentile','EFA percentile']].to_numpy();dom=(x[:,None,:]>=x[None,:,:]).all(2)&(x[:,None,:]>x[None,:,:]).any(2);ii,jj=np.where(dom)
  front=pd.read_csv(M/'03_pareto_analysis/objective_coordinates_and_fronts.csv').set_index('Composition').loc[g.Composition,'front'].to_numpy()
  for name in allmethods:
   v=np.round(g[name].to_numpy(float),8);counts=pd.Series(v).value_counts();ranks=rankdata(-v)
   stat.append(dict(order=int(n),method=name,N=len(g),n_unique=len(counts),n_candidates_in_ties=int(counts[counts>1].sum()),minimum=v.min(),maximum=v.max(),fraction_at_minimum=float((v==v.min()).mean()),fraction_at_maximum=float((v==v.max()).mean()),mean_rank=ranks.mean(),median_rank=np.median(ranks)))
   domstats.append(dict(order=int(n),method=name,dominance_pairs=len(ii),strict_score_reversals=int((v[ii]<v[jj]-1e-12).sum()),dominance_pairs_tied=int((abs(v[ii]-v[jj])<=1e-12).sum())))
   for ref in ['Joint index','Raw EFA','Basin support']:
    r=g[ref].to_numpy();rho=spearmanr(v,r).statistic if np.ptp(v) and np.ptp(r) else np.nan;tau=kendalltau(v,r).statistic if np.ptp(v) and np.ptp(r) else np.nan
    corr.append(dict(order=int(n),method=name,reference=ref,spearman=rho,kendall_tau_b=tau))
   for k in sorted({max(1,int(np.ceil(f*len(g)))) for f in FRACTIONS}):
    w=fraction(v,k);base=fraction(g['Joint index'],k);inter=np.minimum(w,base).sum();union=np.maximum(w,base).sum()
    top.append(dict(order=int(n),N=len(g),method=name,k=k,actual_fraction=k/len(g),Jaccard_with_joint=inter/union,turnover=1-inter/k,front1_selected_allocation=float(w[front==1].sum()),front1_recovery=float(w[front==1].sum()/(front==1).sum()),dominated_selected_allocation=float(w[front>1].sum())))
 pd.DataFrame(stat).to_csv(M/'02_deterministic_rankings/score_distributions.csv',index=False);pd.DataFrame(domstats).to_csv(M/'03_pareto_analysis/dominance_audit.csv',index=False)
 pd.DataFrame(corr).to_csv(M/'02_deterministic_rankings/ranking_agreement.csv',index=False);pd.DataFrame(top).to_csv(M/'02_deterministic_rankings/top_budget_comparisons.csv',index=False)
 (M/'02_deterministic_rankings/source_hashes.json').write_text(json.dumps({'candidate_scores.csv':hashlib.sha256((R/'01_screening_methods/candidate_scores.csv').read_bytes()).hexdigest()},indent=2))
 print('candidate_MCDM_scores.csv',len(out),'rows',len(allmethods),'methods',flush=True)
if __name__=='__main__':main()
