"""Direct paired shortlist comparisons, early-budget checks and closure sensitivity."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np,pandas as pd
from scipy.stats import rankdata
from budget_engine import feasible,choose,stats
R=Path(__file__).resolve().parent
def main():
 m=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv')
 c=json.loads((R/'02_experimental_endpoints/cohorts.json').read_text())
 s=pd.read_csv(R/'01_screening_methods/candidate_scores.csv',float_precision='round_trip').set_index('Composition')
 principal=['Joint index','Raw EFA','EFA percentile','Geometric mean','Arithmetic mean','Minimum percentile','Reversed sequence','Simultaneous intersection','EFA matched-budget frequency']
 out=[];ranks=[];closure=[]
 for co in ['B_complete_vector_retention9','C_Y_free_complete_retention6','D_evenness_vectors11','A_new_six','L_Wang2020_HEC8_3']:
  frame=m[m.record_id.isin(c[co])].reset_index(drop=True);g=s.loc[frame.Composition]
  for method in principal:
   for i,row in frame.iterrows():ranks.append(dict(cohort=co,method=method,record_id=row.record_id,sample=row['sample'],score=g.iloc[i][method],rank=rankdata(-g[method],method='average')[i]))
  for a,b in combinations(principal,2):
   va=g[a].to_numpy();vb=g[b].to_numpy();ra=rankdata(-va);rb=rankdata(-vb)
   for k in range(1,len(frame)+1):
    z=feasible(frame,k,'unrestricted');one=choose(z,va);two=choose(z,vb)
    w1=one.mean(0);w2=two.mean(0)
    families_equal={tuple(x) for x in one}=={tuple(x) for x in two}
    # Independent tie draws quantify realized overlap; equal admissible families are additionally identified.
    ix=one@two.T;union=2*k-ix
    row=dict(cohort=co,methodA=a,methodB=b,k=k,identical_admissible_family=families_equal,expected_Jaccard_independent_ties=np.mean(ix/union),identical_set_fraction_independent_ties=np.mean(ix==k),expected_different_candidates=2*k-2*ix.mean(),identical_rank_positions=int((ra==rb).sum()),discordant_rank_pairs=int(sum((va[i]-va[j])*(vb[i]-vb[j])<0 for i,j in combinations(range(len(frame)),2))))
    for endpoint,col in [('retention','r_min'),('evenness','N_eff_over_n')]:
     if frame[col].notna().all():row['delta_'+endpoint]=stats(one,frame[col])['mean']-stats(two,frame[col])['mean']
    out.append(row)
  if 'r_min_closed' in frame and frame.r_min_closed.notna().all():
   for method in principal:
    for k in range(1,len(frame)+1):
     z=choose(feasible(frame,k,'unrestricted'),g[method].to_numpy())
     closure.append(dict(cohort=co,method=method,k=k,reported_mean=stats(z,frame.r_min)['mean'],closed_mean=stats(z,frame.r_min_closed)['mean']))
 pd.DataFrame(out).to_csv(R/'09_disagreement_analysis/measured_method_pair_decisions.csv',index=False)
 pd.DataFrame(ranks).to_csv(R/'09_disagreement_analysis/measured_rank_positions.csv',index=False)
 pd.DataFrame(closure).to_csv(R/'08_uncertainty_and_robustness/closure_sensitivity.csv',index=False)
 f=m[m.record_id.isin(c['B_complete_vector_retention9'])].reset_index(drop=True);g=s.loc[f.Composition]
 records=[]
 for method in principal:
  for k in [1,2,3,4,5,7,8]:
   z=choose(feasible(f,k,'unrestricted'),g[method].to_numpy())
   records.append(dict(method=method,k=k,mean_retention=stats(z,f.r_min)['mean'],mean_evenness=stats(z,f.N_eff_over_n)['mean'],selected=' | '.join(f.loc[z.mean(0)>0,'sample']),tie_patterns=len(z)))
 pd.DataFrame(records).to_csv(R/'12_tables/preliminary_checks_and_early_budgets.csv',index=False)
 p=pd.DataFrame(out);p=p[(p.cohort=='B_complete_vector_retention9')&(p.methodA=='Joint index')&(p.methodB=='Geometric mean')]
 changed=p[~p.identical_admissible_family]
 (R/'09_disagreement_analysis/practical_equivalence.json').write_text(json.dumps(dict(joint_geometric_different_budgets=changed.k.tolist(),first_seven_same_order=bool(np.array_equal(np.argsort(-g['Joint index'].to_numpy(),kind='stable')[:7],np.argsort(-g['Geometric mean'].to_numpy(),kind='stable')[:7]))),indent=2))
 print(pd.DataFrame(records).query('k==3').to_string(index=False))
if __name__=='__main__':main()
