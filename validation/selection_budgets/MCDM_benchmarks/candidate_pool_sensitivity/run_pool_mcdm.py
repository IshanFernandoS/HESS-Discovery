"""Paired candidate-deletion and chemical restriction sensitivity for MCDM."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,re
import numpy as np,pandas as pd
from scipy.stats import rankdata
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'05_weight_sensitivity'))
from preference_common import load,objectives,scores,sequential,priority
METHODS=['WSM','WPM','TOPSIS_fixed','TOPSIS_vector','VIKOR','Chebyshev','Joint index']
BASE={'Hf','Mo','Nb','Ta','Ti','V','W','Zr'}

def rho(a,b):
 if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:return np.nan
 return float(np.corrcoef(rankdata(a),rankdata(b))[0,1])
def top(score,k,u):return np.lexsort((u,-score))[:k]
def inclusion(score,k):
 lo=rankdata(-score,method='min');hi=rankdata(-score,method='max')
 return np.clip((k-lo+1)/(hi-lo+1),0,1)
def calc(raw,pfrozen,groups,keep,frozen_inputs=False):
 out={method:np.full(len(raw),np.nan) for method in METHODS}
 for n,ids in groups.items():
  ix=ids[keep[ids]]
  if len(ix)==0:continue
  x=pfrozen[ix] if frozen_inputs else objectives(raw[ix])
  val=scores(x)
  for method in METHODS[:-1]:out[method][ix]=val[method]
  out['Joint index'][ix]=sequential(raw[ix,0],raw[ix,1])[1]
 return out

def main():
 start=time.monotonic();full,raw,P,frame,focus=load();rng=np.random.default_rng(20261221)
 groups={int(n):g.index.to_numpy() for n,g in full.groupby('n_metals')};n=len(full)
 fixed=calc(raw,P,groups,np.ones(n,bool));np.testing.assert_allclose(fixed['Joint index'],full['Joint index'],rtol=0,atol=1e-12)
 # Preserve every original measured chemistry in principal random deletion draws.
 master=pd.read_csv(ROOT.parent/'02_experimental_endpoints/master_observations.csv')
 preserve=pd.Index(full.Composition).get_indexer(master.Composition.unique());assert (preserve>=0).all()
 track=set(preserve);rows=[];budget=[];maskrecords=[]
 for fraction in [.25,.50,.75,.90]:
  masks=[]
  for draw in range(1000):
   keep=np.zeros(n,bool)
   for order,ids in groups.items():
    wanted=max(1,int(np.ceil(fraction*len(ids))));mandatory=np.array([i for i in ids if i in track],int)
    eligible=ids[~np.isin(ids,mandatory)];keep[mandatory]=True
    sampled=rng.choice(eligible,size=max(0,wanted-len(mandatory)),replace=False);keep[sampled]=True
   masks.append(keep)
   result=calc(raw,P,groups,keep);u=rng.random(n)
   for order,ids in groups.items():
    ix=ids[keep[ids]];k=max(1,int(np.ceil(.1*len(ix))));kf=max(1,int(np.ceil(.1*len(ids))))
    for method in METHODS:
     val=result[method][ix];old=fixed[method][ix];snew=set(ix[top(val,k,u[ix])]);sold=set(ix[top(old,k,u[ix])]);orig=set(ids[top(fixed[method][ids],kf,u[ids])])
     rows.append(dict(fraction=fraction,draw=draw,order=order,method=method,n_remaining=len(ix),rank_rho=rho(val,old),Jaccard_projected_frozen=len(snew&sold)/len(snew|sold),original_top10_recovery=len(snew&orig)/len(orig),score_MAE=float(np.abs(val-old).mean()),tied_candidate_fraction=float(np.mean(np.unique(val,return_inverse=True,return_counts=True)[2][np.unique(val,return_inverse=True)[1]]>1)),unique_scores=len(np.unique(val))))
   for method in METHODS:
    value=result[method][focus]
    for k in [1,2,3]:
     prob=inclusion(value,k)
     for endpoint in ['r_min','N_eff_over_n']:
      target=frame[endpoint].to_numpy();mean=prob@target/k;oracle=np.sort(target)[-k:].mean()
      budget.append(dict(fraction=fraction,draw=draw,method=method,k=k,endpoint=endpoint,expected_mean=mean,mean_regret=oracle-mean,probability_best=prob[int(np.argmax(target))],retention_rho=rho(value,frame.r_min.to_numpy())))
   if draw in [99,499,999]:print('deletion',fraction,draw+1,flush=True)
  np.savez_compressed(H/f'deletion_masks_{fraction:.2f}.npz',masks=np.stack(masks),compositions=full.Composition.to_numpy(dtype=str))
 pd.DataFrame(rows).to_csv(H/'deletion_rank_draws.csv.gz',index=False);pd.DataFrame(budget).to_csv(H/'deletion_experimental_draws.csv.gz',index=False)
 r=pd.DataFrame(rows);summary=r.groupby(['fraction','order','method']).agg(n_replicates=('draw','size'),median_rank_rho=('rank_rho','median'),rho_p05=('rank_rho',lambda x:x.quantile(.05)),rho_p95=('rank_rho',lambda x:x.quantile(.95)),undefined_rho_fraction=('rank_rho',lambda x:x.isna().mean()),median_Jaccard=('Jaccard_projected_frozen','median'),mean_original_top10_recovery=('original_top10_recovery','mean'),mean_tied_fraction=('tied_candidate_fraction','mean')).reset_index();summary.to_csv(H/'deletion_rank_summary.csv',index=False)
 # Chemical restrictions and targeted removals. Focus observations may be ineligible.
 metalsets=[set(re.findall('[A-Z][a-z]?',c.split(')')[0])) for c in full.Composition]
 conditions={'Y_free':np.array(['Y' not in z for z in metalsets]),'Cr_containing':np.array(['Cr' in z for z in metalsets]),'HEC8_backbone':np.array([BASE<=z for z in metalsets])}
 for q in [4,5,6,7,8]:conditions[f'base_at_least_{q}']=np.array([len(z&BASE)>=q for z in metalsets])
 for label in ['dominated','near_ideal','near_anti_ideal']:
  keep=np.ones(n,bool)
  for order,ids in groups.items():
   possible=np.array([i for i in ids if i not in track],int)
   if not len(possible):continue
   obj=P[possible];mean=obj.mean(1)
   at=int(np.argmax(mean)) if label=='near_ideal' else int(np.argmin(mean))
   keep[possible[at]]=False
  conditions['remove_'+label]=keep
 chemical=[];candidate=[]
 for condition,keep in conditions.items():
  for frozen_inputs in [False,True]:
   values=calc(raw,P,groups,keep,frozen_inputs)
   for method in METHODS:
    valid=np.isfinite(values[method][focus]);ff=frame[valid].reset_index(drop=True);val=values[method][focus][valid]
    for k in range(1,min(3,len(ff))+1):
     pr=inclusion(val,k)
     for endpoint in ['r_min','N_eff_over_n']:
      y=ff[endpoint].to_numpy();chemical.append(dict(condition=condition,frozen_percentile_inputs=frozen_inputs,method=method,n_measured=len(ff),k=k,endpoint=endpoint,expected_mean=float(pr@y/k),oracle_mean=float(np.sort(y)[-k:].mean()),retention_rho=rho(val,ff.r_min.to_numpy())))
    for order in [9,10]:
     ids=groups[order];ix=ids[keep[ids]]
     for i in ix:candidate.append(dict(condition=condition,frozen_percentile_inputs=frozen_inputs,method=method,Composition=full.Composition.iloc[i],order=order,n_pool=len(ix),score=float(values[method][i])))
 pd.DataFrame(chemical).to_csv(H/'chemical_restriction_experimental.csv',index=False);pd.DataFrame(candidate).to_csv(H/'chemical_restriction_candidates.csv.gz',index=False)
 # Exact backbone six-specimen comparison uses only those specimens, preserving4/6 pool sizes.
 focus6=master[master.this_work].copy();f6=pd.Index(full.Composition).get_indexer(focus6.Composition)
 keep=conditions['HEC8_backbone'];calc6=calc(raw,P,groups,keep);rr=[]
 assert keep[groups[9]].sum()==4 and keep[groups[10]].sum()==6
 for method in METHODS:rr.append(dict(method=method,n_HEC9=4,n_HEC10=6,n_measured=6,rho=rho(calc6[method][f6],focus6.r_min.to_numpy()),original_rho=rho(fixed[method][f6],focus6.r_min.to_numpy())))
 pd.DataFrame(rr).to_csv(H/'backbone_six_specimen_comparison.csv',index=False)
 convergence=[]
 for (fraction,order,method),g in r.groupby(['fraction','order','method']):
  for upto in [100,500,1000]:
   z=g[g.draw<upto];convergence.append(dict(fraction=fraction,order=order,method=method,draws=upto,mean_rank_rho=z.rank_rho.mean(),mean_Jaccard=z.Jaccard_projected_frozen.mean()))
 pd.DataFrame(convergence).to_csv(H/'replicate_convergence.csv',index=False)
 (H/'run_manifest.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,seed=20261221,draws_per_fraction=1000,fractions=[.25,.5,.75,.9],methods=METHODS,random_masks='Identical competitor masks for every method, preserving all11 measured nominal chemistries. At least one candidate retained in every nonempty order.',ties='Actual top-k sets use a shared uniform secondary priority for all methods and their projected frozen reference within each draw. Jaccard averages therefore include this paired tie convention. Tied-score fractions are reported.',restrictions='Local percentile reranking and frozen-percentile-input variants. Joint index always recomputes sequential ranks after restriction. No measured outcome is inferred for ineligible candidates.'),indent=2))
 print('Pool MCDM complete',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
