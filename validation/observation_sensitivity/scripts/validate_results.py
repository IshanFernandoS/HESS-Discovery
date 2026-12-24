"""Independent enumeration, frozen identity and endpoint checks."""
from pathlib import Path
from itertools import combinations
import json,hashlib
import numpy as np,pandas as pd
from scipy.stats import rankdata
from loco_engine import evaluate
R=Path(__file__).resolve().parents[1]

def reference(s,y,ry):
 n=len(s);out=np.empty((n-1,2,4))
 for k in range(1,n):
  sets=list(combinations(range(n),k));prior=np.array([sum(s[list(v)]) for v in sets]);chosen=[v for v,p in zip(sets,prior) if p==prior.max()]
  for e in range(2):
   ov=np.array([sum(ry[list(v),e]) for v in sets]);optimal=[set(v) for v,z in zip(sets,ov) if z==ov.max()];w=np.mean([[int(i in v) for i in range(n)] for v in optimal],axis=0)
   pm=np.mean([sum(w[list(v)])/k for v in chosen]);exact=np.mean([set(v) in optimal for v in chosen]);mean=np.mean([np.mean(y[list(v),e]) for v in chosen]);best=max(np.mean(y[list(v),e]) for v in sets)
   out[k-1,e]=[pm,exact,mean,best-mean]
 return out

def main():
 checks=[]
 def check(name,condition,detail=''):
  checks.append(dict(test=name,passed=bool(condition),detail=str(detail)))
  assert condition,(name,detail)
 rng=np.random.default_rng(20261223);largest=0.
 for i in range(100):
  n=3+i%4;s=rng.integers(0,4,n).astype(float);y=rng.integers(0,4,(n,2)).astype(float);ry=y.copy()
  if i%3==0:ry[:2,0]=0
  result=evaluate(s[None,None,:],y,ry)[0][0,0];ref=reference(s,y,ry);err=float(abs(result-ref).max());largest=max(largest,err)
  assert err<2e-12,(s,y,result,ref)
 check('100 independent brute-force tests: boundary ties, endpoint ties and exact-set probabilities',True,largest)
 f=pd.read_csv(R/'01_input_inventory/original_nine_records.csv',float_precision='round_trip');v=pd.read_csv(R/'01_input_inventory/original_vector_provenance.csv',float_precision='round_trip').set_index('record_id');errors=[]
 for _,r in f.iterrows():
  vv=v.loc[r.record_id];values=np.array(list(json.loads(vv.reported_cation_percentages_json).values()),float);x=values/values.sum();positive=x>0;even=np.exp(-np.sum(x[positive]*np.log(x[positive])))/r.n_metals;ret=r.n_metals*values.min()/100
  errors.append(dict(record_id=r.record_id,r_min_cached=r.r_min,r_min_recomputed=ret,N_eff_over_n_cached=r.N_eff_over_n,N_eff_over_n_recomputed=even,vector_sum_percent=values.sum(),source=vv.vector_source_doi,scope=vv.vector_sampling_scope,retention_uses_reported_metal_percent=True))
  assert abs(ret-r.r_min)<2e-12 and abs(even-r.N_eff_over_n)<2e-12
 pd.DataFrame(errors).to_csv(R/'15_tests/endpoint_verification.csv',index=False)
 check('Original endpoint definitions reproduced from all nine reported vectors',True)
 cache=np.load(R/'01_input_inventory/frozen_measured_priorities.npz');check('5000 paired IDs and five seeds',np.array_equal(cache['draw_ids'],np.arange(5000)) and np.array_equal(cache['sampling_seed'],np.repeat([11,23,42,71,101],1000)))
 check('Unique original chemistries',f.record_id.is_unique and f.Composition.nunique()==9)
 universe=pd.read_csv(R/'01_input_inventory/frozen_candidate_universe.csv');check('3301 unchanged full-universe candidate records',len(universe)==3301 and universe.Composition.is_unique)
 scenarios=pd.read_csv(R/'01_input_inventory/scenarios.csv');check('Exactly 9/6/6 primary numerical omissions',[len(scenarios[(scenarios.cohort.eq(c))&scenarios['mode'].eq('numerical')&scenarios.omitted.ne('NONE')]) for c in ['A_nine','B_Yfree_six','C_new_six']]==[9,6,6])
 checked=0
 for _,case in scenarios.iterrows():
  z=np.load(R/case.path);ids=z['record_ids'].tolist();check('Pair identity and omitted-observation exclusion: '+case.cohort+'/'+case.omitted+'/'+case['mode'],np.array_equal(z['draw_ids'],cache['draw_ids']) and (case.omitted=='NONE' or case.omitted not in ids) and len(ids)==case.n and np.array_equal(z['budgets'],np.arange(1,case.n)))
  # Independently enumerate selected archived cases across methods and all budgets.
  idx=[cache['record_ids'].tolist().index(x) for x in ids];y=f.set_index('record_id').loc[ids,['r_min','N_eff_over_n']].to_numpy();ry=y.copy()
  if case['mode']=='Y_tied':ry[f.set_index('record_id').loc[ids,'Y_present'].to_numpy().astype(bool),0]=0
  for draw in [0,999,1000,4999]:
   for method in [0,3,10,12,15]:
    ref=reference(cache['scores'][draw,method,idx],y,ry);assert np.max(abs(ref-z['metrics'][draw,method]))<3e-12;checked+=1
  if case['mode']=='Y_tied':
   numerical=next(x for x in scenarios.itertuples() if x.cohort==case.cohort and x.omitted==case.omitted and x.mode=='numerical');n=np.load(R/numerical.path)
   assert np.array_equal(z['metrics'][:,:,:,:,2:],n['metrics'][:,:,:,:,2:])
   assert np.array_equal(z['metrics'][:,:,:,1],n['metrics'][:,:,:,1])
 check('Independent brute-force archived score cases',True,checked)
 check('Y rank ties leave numerical means/regrets and evenness unchanged',True)
 p=pd.read_csv(R/'06_paired_comparisons/paired_distribution_summaries.csv');check('All positive/tied/negative draw fractions sum to one',np.max(abs(p.positive+p.tied+p.negative-1))<1e-12)
 base=json.loads((R/'02_baseline_reproduction/baseline_verification.json').read_text());check('All 32 user-specified targets reproduce within rounding',base['failed_provided_targets']==0 and base['provided_targets_verified']==32)
 # Stored paired means must equal independent differences of scenario method means.
 a=pd.read_csv(R/'06_paired_comparisons/aggregate_metrics.csv');keys=['cohort','omitted','mode','endpoint','metric']
 pp=p[p.metric.isin(a.metric.unique())&p.sampling_seed.astype(str).eq('all')].copy()
 comp=a.rename(columns={'method':'comparator','value':'comparator_mean'})[keys+['comparator','comparator_mean']]
 joint=a[a.method.eq('Joint-selection index')].rename(columns={'value':'joint_mean'})[keys+['joint_mean']]
 paired=pp.merge(comp,on=keys+['comparator'],validate='one_to_one').merge(joint,on=keys,validate='many_to_one')
 assert len(paired)==len(pp) and not paired[['comparator_mean','joint_mean']].isna().any().any()
 sign=np.where(paired.metric.eq('budget_average_regret'),-1,1)
 mx=float(abs((paired.joint_mean-paired.comparator_mean)*sign-paired['mean']).max())
 check('Paired means agree with independent method means and regret direction',mx<2e-12,mx)
 # Optional original source check; portable reproduction retains provenance if originals absent.
 inv=pd.read_csv(R/'01_input_inventory/source_inventory.csv');hashes=[]
 for _,r in inv.iterrows():
  path=R.parent/r.project_relative_path
  if path.exists():
   h=hashlib.sha256(path.read_bytes()).hexdigest();assert h==r.sha256;hashes.append(dict(key=r.key,status='original file unchanged',sha256=h))
  else:hashes.append(dict(key=r.key,status='original external source not bundled; use frozen measured cache',sha256=r.sha256))
 pd.DataFrame(hashes).to_csv(R/'15_tests/original_input_hash_recheck.csv',index=False)
 pd.DataFrame(checks).to_csv(R/'15_tests/automated_check_results.csv',index=False)
 (R/'15_tests/validation_summary.json').write_text(json.dumps(dict(passed=len(checks),failed=0,independent_random_bruteforce_cases=100,archived_bruteforce_comparisons=checked,maximum_random_test_error=largest,maximum_paired_mean_error=mx,original_sources_available=sum(x['status']=='original file unchanged' for x in hashes)),indent=2))
 print('Validation passed:',len(checks),'checks;',checked,'archived brute-force comparisons.')

if __name__=='__main__':main()
