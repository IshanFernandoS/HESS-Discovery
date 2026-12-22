"""Exact subset multiobjective budget and weighted pairwise comparisons."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from itertools import combinations
import sys,json,hashlib,time
import numpy as np,pandas as pd
from scipy.stats import spearmanr,kendalltau,rankdata
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
sys.path.insert(0,str(ROOT))
from budget_engine import feasible,choose
PAIR=H/'weighted_pairs'
REFF=[(0.,0.),(0.,.8),(0.,.9)]
ACCEPT=[(.20,.90),(.25,.95),(.50,.95),(.50,.975),(.75,.975)]
SCENARIOS=['unrestricted','order_balanced','source_balanced','unique_chemistry']
def hv(points,ref):
 a=np.asarray(points,float);a=a[(a[:,0]>ref[0])&(a[:,1]>ref[1])]
 if not len(a):return 0.
 a=a[np.argsort(a[:,0])];width=np.diff(np.r_[ref[0],a[:,0]])
 height=np.maximum.accumulate((a[:,1]-ref[1])[::-1])[::-1]
 return float(width@height)
def pareto(points):
 v=np.asarray(points,float)
 return np.array([not np.any(np.all(v>=p,axis=1)&np.any(v>p,axis=1)) for p in v])
def write(name,d):pd.DataFrame(d).to_csv(H/name,index=False)
def main():
 t=time.monotonic();master=ROOT/'02_experimental_endpoints/master_observations.csv'
 d=pd.read_csv(master,float_precision='round_trip')
 newscore=ROOT/'16_MCDM_benchmarks/02_deterministic_rankings/candidate_MCDM_scores.csv'
 if not newscore.exists():newscore=ROOT.parent/'NPJ_COMPUTATIONAL_VALIDATION/01_screening_baselines/candidate_scores.csv'
 scores=pd.read_csv(newscore,float_precision='round_trip').set_index('Composition')
 # Apply the same downstream precision convention as the scalar budget analysis.
 frozen_columns=set(pd.read_csv(ROOT/'01_screening_methods/candidate_scores.csv',nrows=0).columns)
 rounded=[c for c in scores.columns if c not in frozen_columns]
 if rounded:scores.loc[:,rounded]=scores[rounded].round(12)
 methods=[x for x in scores.columns if x!='n_metals']
 assert len(methods)>=20
 d['order']=d.n_metals.astype(int)
 same=d.supports_joint_endpoint_common_basis & d.r_min.notna() & d.N_eff_over_n.notna()
 co={'same_basis_complete':d[same].copy(),'same_basis_Y_free':d[same & d.Y_present.eq(0)].copy(),'new_specimens':d[d.this_work].copy()}
 assert [len(x) for x in co.values()]==[9,6,6]
 endpoint=[];perf=[];utility=[];degeneracy=[];accept_table=[];equiv=[]
 for cohort,frame in co.items():
  frame=frame.reset_index(drop=True);outcomes=frame[['r_min','N_eff_over_n']].to_numpy();front=pareto(outcomes)
  for i,rr in frame.iterrows():endpoint.append(dict(cohort=cohort,record_id=rr.record_id,Composition=rr.Composition,r_min=rr.r_min,evenness=rr.N_eff_over_n,pareto_nondominated=bool(front[i]),dominates_all=bool(np.all(outcomes<=outcomes[i]+1e-14))))
  degeneracy.append(dict(cohort=cohort,n=len(frame),n_front=int(front.sum()),global_dominator=';'.join(frame.loc[np.all(outcomes[:,None,:]>=outcomes[None,:,:],axis=(1,2)),'record_id']),U_min_equals_retention=bool(np.allclose(outcomes.min(1),outcomes[:,0],rtol=0,atol=1e-12)),endpoint_min_retention=outcomes[:,0].min(),endpoint_max_retention=outcomes[:,0].max(),endpoint_min_evenness=outcomes[:,1].min(),endpoint_max_evenness=outcomes[:,1].max()))
  local=scores.loc[frame.Composition,methods].to_numpy()
  for scenario in SCENARIOS:
   for k in range(1,len(frame)+1):
    z=feasible(frame,k,scenario)
    if not len(z):continue
    selected=[outcomes[row.astype(bool)] for row in z]
    metrics={}
    metrics['mean_retention']=z@outcomes[:,0]/k
    metrics['mean_evenness']=z@outcomes[:,1]/k
    metrics['pareto_recovery']=z@front/max(1,front.sum())
    metrics['any_pareto']=((z@front)>0).astype(float)
    metrics['mean_worst_component_utility']=z@outcomes.min(1)/k
    for ref in REFF:metrics[f'hypervolume_{ref[0]:g}_{ref[1]:g}']=np.array([hv(a,ref) for a in selected])
    for r,e in ACCEPT:
     acceptable=(outcomes[:,0]>=r)&(outcomes[:,1]>=e)
     metrics[f'joint_acceptable_fraction_{r:g}_{e:g}']=z@acceptable/k
     metrics[f'any_joint_acceptable_{r:g}_{e:g}']=((z@acceptable)>0).astype(float)
     metrics[f'all_joint_acceptable_{r:g}_{e:g}']=((z@acceptable)==k).astype(float)
    # Lookup selected mask IDs; all nonlinear statistics are computed per actual mask.
    ids={tuple(row):i for i,row in enumerate(z)}
    decisions={m:np.array([ids[tuple(row)] for row in choose(z,local[:,j])]) for j,m in enumerate(methods)}
    for method,ix in decisions.items():
     for metric,values in metrics.items():
      actual=float(values[ix].mean());oracle=float(values.max());random=float(values.mean())
      perf.append(dict(cohort=cohort,n=len(frame),scenario=scenario,k=k,method=method,metric=metric,value=actual,oracle_value=oracle,random_value=random,regret=oracle-actual,possible_shortlists=len(ix),feasible_shortlists=len(z)))
    lo=outcomes.min(0);span=outcomes.max(0)-lo
    rangescaled=np.divide(outcomes-lo,span,out=np.zeros_like(outcomes),where=span>0)
    for scaling,value in [('natural',outcomes),('empirical_range_exploratory',rangescaled)]:
     for w in np.arange(0,1.01,.1):
      u=w*value[:,0]+(1-w)*value[:,1];allmeans=z@u/k;best=allmeans.max();rand=allmeans.mean()
      for method,ix in decisions.items():utility.append(dict(cohort=cohort,scenario=scenario,k=k,method=method,scaling=scaling,weight_retention=round(float(w),1),expected_mean_utility=float(allmeans[ix].mean()),oracle_mean_utility=float(best),random_mean_utility=float(rand),mean_utility_regret=float(best-allmeans[ix].mean())))
  for i,a in enumerate(methods):
   for j,b in enumerate(methods[:i]):
    if np.array_equal(rankdata(local[:,i]),rankdata(local[:,j])):equiv.append(dict(cohort=cohort,method_A=a,method_B=b,identical_weak_order=True))
 write('pareto_membership.csv',endpoint);write('pareto_degeneracy.csv',degeneracy);write('multiobjective_budget_performance.csv',perf);write('combined_utility_sensitivity.csv',utility);write('ranking_order_equalities.csv',equiv)
 print('Multiobjective complete',len(perf),len(utility),flush=True)
 # Report-level pair data, with same-chemistry pairs identified and embargoed.
 pairco={'complete_retention':d[same],'complete_retention_Y_free':d[same & d.Y_present.eq(0)],'new_specimens':d[d.this_work],'pooled_retention_reports':d[d.r_min.notna()],'evenness_available':d[d.N_eff_over_n.notna()],'evenness_Y_free':d[d.N_eff_over_n.notna() & d.Y_present.eq(0)]}
 aggregate=[]
 for composition,g in d.groupby('Composition',sort=False):
  row=g.iloc[0].copy();row['record_id']=';'.join(g.record_id)
  for endpoint in ['r_min','N_eff_over_n']:row[endpoint]=g[endpoint].mean()
  row['r_min_reported_yerror']=np.nan;row['r_min_uncertainty_definition']='Repeated chemistry endpoint mean without invented precision'
  aggregate.append(row)
 pairco['chemistry_aggregated']=pd.DataFrame(aggregate)
 pairco['Y_free_reports']=d[d.Y_present.eq(0)]
 pairco['Cr_containing_reports']=d[d.Composition.str.contains('Cr')]

 rows=[];summary=[];assoc=[]
 for cohort,frame0 in pairco.items():
  for endpoint in ['r_min','N_eff_over_n']:
   frame=frame0[frame0[endpoint].notna()].reset_index(drop=True)
   if len(frame)<2:continue
   v=frame[endpoint].to_numpy();dd=scores.loc[frame.Composition,methods].to_numpy()
   a,b=np.triu_indices(len(frame),1);dy=v[a]-v[b];ab=np.abs(dy)
   samechem=frame.Composition.to_numpy()[a]==frame.Composition.to_numpy()[b]
   orders=frame.n_metals.to_numpy();Y=frame.Y_present.to_numpy().astype(bool)
   cr=frame.Composition.str.contains('Cr').to_numpy()
   metal=lambda c:set(__import__('re').findall('[A-Z][a-z]?',c.split(')')[0]))
   sets=frame.Composition.map(metal).tolist()
   swaps=np.array([len(sets[i]-sets[j])==len(sets[j]-sets[i])==1 for i,j in zip(a,b)])
   sigma=frame.r_min_reported_yerror.to_numpy() if 'r_min_reported_yerror' in frame else np.full(len(frame),np.nan)
   valid_sd=np.isfinite(sigma)&(sigma>0)
   if 'r_min_uncertainty_definition' in frame:valid_sd &= frame.r_min_uncertainty_definition.fillna('').str.contains('between-region SD',regex=False).to_numpy()
   if endpoint!='r_min':valid_sd[:]=False
   supported=valid_sd[a]&valid_sd[b]
   smalldiff=.20 if endpoint=='r_min' else .02
   scopes={'all':np.ones(len(a),bool),'same_order':orders[a]==orders[b],'different_order':orders[a]!=orders[b],'Y_free':~Y[a]&~Y[b],'Cr_both':cr[a]&cr[b],'Cr_either':cr[a]|cr[b],'single_substitution':swaps,'large_contrast':ab>=smalldiff,'small_contrast':ab<smalldiff}
   for mi,method in enumerate(methods):
    delta=dd[a,mi]-dd[b,mi];ps=np.sign(delta);ps[np.abs(delta)<1e-12]=0
    truth=np.sign(dy);credit=(ps*truth+1)/2
    for j in range(len(a)):
     rows.append(dict(cohort=cohort,endpoint=endpoint,method=method,A_id=frame.record_id.iloc[a[j]],B_id=frame.record_id.iloc[b[j]],A_composition=frame.Composition.iloc[a[j]],B_composition=frame.Composition.iloc[b[j]],delta_outcome=dy[j],delta_score=delta[j],absolute_outcome_difference=ab[j],credit=credit[j],prediction_tie=ps[j]==0,experimental_tie=ab[j]<=1e-12,same_chemistry=bool(samechem[j]),same_source_group=frame.dependency_group.iloc[a[j]]==frame.dependency_group.iloc[b[j]],same_order=orders[a[j]]==orders[b[j]],Y_free=bool(~Y[a[j]]&~Y[b[j]]),single_substitution=bool(swaps[j]),SD_band_pair_available=bool(supported[j]),reported_SD_band_overlap=bool(ab[j]<=sigma[a[j]]+sigma[b[j]]) if supported[j] else np.nan))
    for scope,mask in scopes.items():
     for sense in ['exact_outcome','reported_SD_band_overlap']:
      test=mask&~samechem
      if sense=='reported_SD_band_overlap':test &= supported
      outtie=(ab<=1e-12) if sense=='exact_outcome' else ab<=(sigma[a]+sigma[b])
      test &= ~outtie
      ww=ab[test]
      summary.append(dict(cohort=cohort,endpoint=endpoint,method=method,scope=scope,indifference=sense,n_records=len(frame),n_unique_chemistries=frame.Composition.nunique(),n_source_groups=frame.dependency_group.nunique(),eligible_pairs=int(test.sum()),experimental_ties=int((mask&outtie&~samechem).sum()),repeated_chemistry_pairs_excluded=int((mask&samechem).sum()),prediction_ties=int((ps[test]==0).sum()),correct=int((credit[test]==1).sum()),incorrect=int((credit[test]==0).sum()),concordance=float(credit[test].mean()) if test.any() else np.nan,weighted_concordance=float(ww@credit[test]/ww.sum()) if ww.sum()>0 else np.nan,total_absolute_outcome_weight=float(ww.sum()),large_contrast_threshold=smalldiff))
    assoc.append(dict(cohort=cohort,endpoint=endpoint,method=method,n=len(frame),spearman=spearmanr(dd[:,mi],v).statistic,kendall_tau_b=kendalltau(dd[:,mi],v).statistic))
 pd.DataFrame(rows).to_csv(PAIR/'pairwise_records.csv.gz',index=False);pd.DataFrame(summary).to_csv(PAIR/'weighted_pairwise_concordance.csv',index=False);pd.DataFrame(assoc).to_csv(PAIR/'rank_associations.csv',index=False)
 (H/'run_manifest.json').write_text(json.dumps(dict(seconds=time.monotonic()-t,methods=len(methods),master_sha256=hashlib.sha256(master.read_bytes()).hexdigest(),scores_sha256=hashlib.sha256(newscore.read_bytes()).hexdigest(),tie_rule='Uniform exact shortlist subsets. Score deltas under1e-12 are pairwise ties. Source and chemistry dependence recorded. No pair-level significance test.',hypervolume_references=REFF,utility_weights=np.arange(0,1.01,.1).tolist()),indent=2))
 print('Pairwise complete',len(rows),len(summary),flush=True)
if __name__=='__main__':main()
