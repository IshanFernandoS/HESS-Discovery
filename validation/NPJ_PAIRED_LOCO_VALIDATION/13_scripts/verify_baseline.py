"""Verify original fixed-cohort targets before interpreting any LOCO differences."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from loco_engine import evaluate
R=Path(__file__).resolve().parents[1]
TARGETS={'Raw predicted EFA':(53.57,6.50),'Within-order EFA percentile':(52.12,4.44),'Arithmetic mean':(69.94,23.23),'Fixed-ideal TOPSIS':(69.81,24.32),'Vector-normalized TOPSIS':(68.88,22.28),'VIKOR':(56.97,2.84),'Chebyshev':(67.57,22.48),'Pareto percentile':(64.07,18.25),'Pareto depth':(41.73,.17),'Reversed sequential':(71.27,26.36),'Independent intersection':(70.27,24.57),'Joint-selection index':(72.62,28.32)}

def main():
 I=R/'01_input_inventory';z=np.load(I/'frozen_measured_priorities.npz');names=z['methods'].tolist();ids=z['record_ids'].tolist()
 f=pd.read_csv(I/'original_nine_records.csv',float_precision='round_trip').set_index('record_id');cohorts=json.loads((I/'cohorts.json').read_text());rows=[];baseline=[]
 for cname in ['A_nine','B_Yfree_six','C_new_six']:
  records=cohorts[cname];ix=[ids.index(i) for i in records];y=f.loc[records,['r_min','N_eff_over_n']].to_numpy();a,_,_,_=evaluate(z['scores'][:,:,ix],y);n=len(records)
  for m,method in enumerate(names):
   baseline.append(dict(cohort=cname,method=method,precision3_percent=100*a[:,m,2,0,0].mean(),exact3_percent=100*a[:,m,2,0,1].mean(),mean_retention=a[:,m,:,0,2].mean(),mean_evenness=a[:,m,:,1,2].mean()))
   if cname=='A_nine' and method in TARGETS:
    for metric,reported in zip(['Precision@3','Exact top-three'],TARGETS[method]):
     actual=100*a[:,m,2,0,0 if metric=='Precision@3' else 1].mean();rows.append(dict(method=method,cohort=cname,endpoint=metric,reported_value=reported,recomputed_value=actual,absolute_difference=abs(actual-reported),tolerance=.005,rounding_agreement=abs(actual-reported)<=.005,verification_status='verified' if abs(actual-reported)<=.005 else 'failed',reference='User task and archived manuscript benchmark'))
   if method in ['Joint-selection index','Raw predicted EFA'] and cname in ['A_nine','B_Yfree_six']:
    refs={('Joint-selection index','A_nine'):[.4966,.9673],('Joint-selection index','B_Yfree_six'):[.5582,.9764],('Raw predicted EFA','A_nine'):[.5062,.9690],('Raw predicted EFA','B_Yfree_six'):[.5514,.9757]}[method,cname]
    for e,(endpoint,ref) in enumerate(zip(['r_min','N_eff_over_n'],refs)):
     actual=a[:,m,:,e,2].mean();rows.append(dict(method=method,cohort=cname,endpoint='Budget-averaged '+endpoint,reported_value=ref,recomputed_value=actual,absolute_difference=abs(actual-ref),tolerance=.00005,rounding_agreement=abs(actual-ref)<=.00005,verification_status='verified' if abs(actual-ref)<=.00005 else 'failed',reference='User task and original archived numeric summaries'))
  if cname=='A_nine':
   top_r=set(np.argsort(-y[:,0])[:3]);top_e=set(np.argsort(-y[:,1])[:3]);assert top_r==top_e
   (R/'02_baseline_reproduction/original_top_three.json').write_text(json.dumps({'r_min':[records[j] for j in sorted(top_r)],'N_eff_over_n':[records[j] for j in sorted(top_e)]},indent=2))
  if cname=='B_Yfree_six':
   actual=a[:,names.index('VIKOR'),:,1,2].mean();rows.append(dict(method='VIKOR',cohort=cname,endpoint='Budget-averaged N_eff_over_n',reported_value=.9670,recomputed_value=actual,absolute_difference=abs(actual-.9670),tolerance=.00005,rounding_agreement=abs(actual-.9670)<=.00005,verification_status='documented_previous_manuscript_discrepancy' if abs(actual-.9670)>.00005 else 'verified',reference='Prior supplied 64-page manuscript; no altered output used'))
 d=pd.DataFrame(rows);d.to_csv(R/'02_baseline_reproduction/baseline_reproduction_audit.csv',index=False,float_format='%.17g');pd.DataFrame(baseline).to_csv(R/'02_baseline_reproduction/full_method_baselines.csv',index=False,float_format='%.17g')
 assert not d.verification_status.eq('failed').any(),d[d.verification_status.eq('failed')].to_string(index=False)
 (R/'02_baseline_reproduction/baseline_verification.json').write_text(json.dumps(dict(provided_targets_verified=int(d.verification_status.eq('verified').sum()),failed_provided_targets=0,previous_manuscript_discrepancies=int(d.verification_status.eq('documented_previous_manuscript_discrepancy').sum()),new_inference=False,old_omission_results='Only static deterministic omission summaries found; no equivalent paired draw-level investigation found in the current packages.'),indent=2))
 print(d[['method','cohort','endpoint','recomputed_value','verification_status']].to_string(index=False),flush=True)
if __name__=='__main__':main()
