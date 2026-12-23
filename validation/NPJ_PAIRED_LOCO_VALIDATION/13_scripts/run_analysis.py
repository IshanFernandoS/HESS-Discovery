"""Paired experimental observation omission from unchanged full-universe priorities."""
from pathlib import Path
import json,time,itertools
import numpy as np,pandas as pd
from scipy.stats import spearmanr,kendalltau
from loco_engine import evaluate,distribution,ENDPOINTS,METRICS,rank_with_tolerance
R=Path(__file__).resolve().parents[1]

def main():
 start=time.perf_counter();I=R/'01_input_inventory'
 cache=np.load(I/'frozen_measured_priorities.npz',allow_pickle=False)
 scores=cache['scores'];methods=cache['methods'].tolist();ids=cache['record_ids'].tolist();seeds=cache['sampling_seed'];det=cache['deterministic']
 frame=pd.read_csv(I/'original_nine_records.csv',float_precision='round_trip').set_index('record_id')
 defs=pd.read_csv(I/'method_definitions.csv');roles=dict(zip(defs.method,defs.role));cohorts=json.loads((I/'cohorts.json').read_text())
 joint=methods.index('Joint-selection index');comparators=[i for i in range(len(methods)) if i!=joint]
 metrics_summary=[];paired_summary=[];oracle_rows=[];inclusion_rows=[];cases=[];aggregate_rows=[];ranks=[];corr=[];corr_pair=[]
 baselines={};mass_checks=[]
 folders={'A_nine':'03_primary_nine_compositions','B_Yfree_six':'04_y_free_sensitivity','C_new_six':'05_new_experimental_series','Wang_source_three':'09_source_sensitivity'}
 for cname,members in cohorts.items():
  omissions=[None]+(members if cname!='Wang_source_three' else [])
  for omitted in omissions:
   remain=[i for i in members if i!=omitted];idx=[ids.index(i) for i in remain];f=frame.loc[remain];y=f[ENDPOINTS].to_numpy(float);s=scores[:,:,idx]
   for mode in ['numerical','Y_tied']:
    if mode=='Y_tied' and (cname in ['B_Yfree_six','Wang_source_three']):continue
    ry=y.copy()
    if mode=='Y_tied':
     use=f.Y_present.to_numpy().astype(bool);ry[use,0]=0.
    a,inc,oracles,mass=evaluate(s,y,ry);n=len(remain);omit='NONE' if omitted is None else omitted
    stem=cname+'__'+omit.replace(' ','_')+'__'+mode
    folder=R/('02_baseline_reproduction' if omitted is None else folders[cname]);path=folder/(stem+'.npz')
    np.savez_compressed(path,metrics=a,draw_ids=cache['draw_ids'],sampling_seed=seeds,pass_within_seed=cache['pass_within_seed'],methods=np.array(methods),endpoints=np.array(ENDPOINTS),metric_names=np.array(METRICS),record_ids=np.array(remain),budgets=np.arange(1,n))
    cases.append(dict(cohort=cname,omitted=omit,mode=mode,n=n,records_json=json.dumps(remain),path=path.relative_to(R).as_posix(),draws=5000,methods=len(methods),computational_pool_unchanged=True))
    mass_checks.append(dict(cohort=cname,omitted=omit,mode=mode,maximum_membership_sum_error=mass))
    if omitted is None:baselines[cname,mode]=a
    for o in oracles:
     for j,rid in enumerate(remain):oracle_rows.append(dict(cohort=cname,omitted=omit,mode=mode,endpoint=o['endpoint'],k=o['k'],record_id=rid,required=bool(o['required'][j]),allowed=bool(o['allowed'][j]),oracle_inclusion_weight=o['weights'][j],numerical_oracle_mean=o['numerical_oracle_mean'],ordinal_oracle_expected_mean=o['ordinal_oracle_expected_mean']))
    mean=a.mean(0)
    for j,method in enumerate(methods):
     for k in range(1,n):
      for pos,rid in enumerate(remain):inclusion_rows.append(dict(cohort=cname,omitted=omit,mode=mode,method=method,k=k,record_id=rid,inclusion_frequency=inc[j,k-1,pos]))
      for e,endpoint in enumerate(ENDPOINTS):
       for q,metric in enumerate(METRICS):metrics_summary.append(dict(cohort=cname,omitted=omit,mode=mode,n=n,method=method,role=roles[method],endpoint=endpoint,k=k,metric=metric,mean=float(mean[j,k-1,e,q])))
    # Exact same draws are used for every comparator. All sign differences favour joint.
    delta=a[:,joint,None]-a[:,comparators]
    delta[:,:,:,:,3]*=-1
    source_a=baselines[cname,mode]
    summaries={'budget_average_mean':a[:,:,:,:,2].mean(2),'budget_average_regret':a[:,:,:,:,3].mean(2)}
    if n>3:summaries.update({'precision_at3':a[:,:,2,:,0],'exact_at3':a[:,:,2,:,1]})
    # Common-budget full baseline, matched to each omission's maximum.
    for metric,v in summaries.items():
     for j,method in enumerate(methods):
      for e,endpoint in enumerate(ENDPOINTS):aggregate_rows.append(dict(cohort=cname,omitted=omit,mode=mode,n=n,method=method,role=roles[method],endpoint=endpoint,metric=metric,value=float(v[:,j,e].mean())))
    compact=[];compact_names=[]
    for metric,v in summaries.items():
     gap=v[:,joint,None,:]-v[:,comparators,:]
     if metric=='budget_average_regret':gap=-gap
     compact.append(gap);compact_names.append(metric)
     for seed in ['all',11,23,42,71,101]:
      subset=np.ones(len(seeds),bool) if seed=='all' else seeds==seed;ds=distribution(gap[subset])
      for j,mi in enumerate(comparators):
       for e,endpoint in enumerate(ENDPOINTS):paired_summary.append(dict(cohort=cname,omitted=omit,mode=mode,n=n,comparator=methods[mi],role=roles[methods[mi]],endpoint=endpoint,metric=metric,k=3 if 'at3' in metric else 'all_nontrivial',sampling_seed=str(seed),**{key:float(val[j,e]) for key,val in ds.items()}))
    np.savez_compressed(R/'06_paired_comparisons'/(stem+'.npz'),paired_differences=np.stack(compact,axis=-1),comparators=np.array([methods[i] for i in comparators]),endpoints=np.array(ENDPOINTS),metric_names=np.array(compact_names),draw_ids=cache['draw_ids'],sampling_seed=seeds)
    # Full per-budget paired distributions and all seed-specific versions.
    for seed in ['all',11,23,42,71,101]:
     use=np.ones(len(seeds),bool) if seed=='all' else seeds==seed;ds=distribution(delta[use])
     for j,mi in enumerate(comparators):
      for k in range(1,n):
       for e,endpoint in enumerate(ENDPOINTS):
        for q,metric in enumerate(METRICS):paired_summary.append(dict(cohort=cname,omitted=omit,mode=mode,n=n,comparator=methods[mi],role=roles[methods[mi]],endpoint=endpoint,metric=metric,k=k,sampling_seed=str(seed),**{key:float(val[j,k-1,e,q]) for key,val in ds.items()}))
    # Method rank summaries, primary-only and inclusive of explicitly labelled diagnostics.
    for metric,v in summaries.items():
     for e,endpoint in enumerate(ENDPOINTS):
      values=v[:,:,e].mean(0)
      for scope in ['primary13','all_methods']:
       use=[j for j,m in enumerate(methods) if scope=='all_methods' or roles[m]=='primary'];vals=values[use];rr=rank_with_tolerance(vals,higher=metric!='budget_average_regret');best=vals.min() if metric=='budget_average_regret' else vals.max();winners=abs(vals-best)<=1e-12
       for q,j in enumerate(use):ranks.append(dict(cohort=cname,omitted=omit,mode=mode,endpoint=endpoint,metric=metric,ranking_scope=scope,method=methods[j],rank=rr[q],value=values[j],first_place=bool(winners[q]),first_place_tied=bool(winners[q] and winners.sum()>1),outright_first=bool(winners[q] and winners.sum()==1),top3=bool(rr[q]<=3)))
    # Deterministic rank associations; numerical rank sensitivity never refits priorities.
    for e,endpoint in enumerate(ENDPOINTS):
     target=ry[:,e]
     for j,method in enumerate(methods):
      v=det[j,idx];rho=float(spearmanr(v,target).statistic) if np.ptp(v)>0 and np.ptp(target)>0 else np.nan;tau=float(kendalltau(v,target).statistic) if np.ptp(v)>0 and np.ptp(target)>0 else np.nan
      for scope in ['all','same_order','cross_order']:
       good=bad=st=ot=0;pairs=0
       for left,right in itertools.combinations(range(n),2):
        same=f.n_metals.iloc[left]==f.n_metals.iloc[right]
        if (scope=='same_order' and not same) or (scope=='cross_order' and same):continue
        pairs+=1;dy=np.sign(target[left]-target[right]);dx=np.sign(v[left]-v[right])
        if dy==0:ot+=1
        elif dx==0:st+=1
        elif dx==dy:good+=1
        else:bad+=1
       den=good+bad+st;concordance=(good+.5*st)/den if den else np.nan
       corr.append(dict(cohort=cname,omitted=omit,mode=mode,endpoint=endpoint,method=method,role=roles[method],pair_scope=scope,n=n,spearman=rho if scope=='all' else np.nan,kendall_tau_b=tau if scope=='all' else np.nan,concordance=concordance,pairs=pairs,outcome_ties=ot,score_ties=st,concordant=good,discordant=bad))
    print(cname,omit,mode,'N',n,'seconds',round(time.perf_counter()-start,1),flush=True)
 pd.DataFrame(cases).to_csv(R/'01_input_inventory/scenarios.csv',index=False)
 pd.DataFrame(metrics_summary).to_csv(R/'06_paired_comparisons/per_budget_metrics.csv',index=False,float_format='%.17g')
 pd.DataFrame(aggregate_rows).to_csv(R/'06_paired_comparisons/aggregate_metrics.csv',index=False,float_format='%.17g')
 pd.DataFrame(paired_summary).to_csv(R/'06_paired_comparisons/paired_distribution_summaries.csv',index=False,float_format='%.17g')
 pd.DataFrame(oracle_rows).to_csv(R/'06_paired_comparisons/oracle_memberships.csv',index=False,float_format='%.17g')
 pd.DataFrame(inclusion_rows).to_csv(R/'06_paired_comparisons/selection_inclusion.csv',index=False,float_format='%.17g')
 pd.DataFrame(ranks).to_csv(R/'07_rank_stability/scenario_method_ranks.csv',index=False,float_format='%.17g')
 pd.DataFrame(corr).to_csv(R/'08_correlation_sensitivity/deterministic_associations.csv',index=False,float_format='%.17g')
 pd.DataFrame(mass_checks).to_csv(R/'15_tests/membership_mass_checks.csv',index=False)
 (R/'00_audit/execution_metadata.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,scenarios=len(cases),draws=5000,methods=len(methods),GNN_inference_run=False,models_refitted=False,computational_pool_size=3301),indent=2))
 print('All draw-level, paired and deterministic omission results saved.',flush=True)
if __name__=='__main__':main()
