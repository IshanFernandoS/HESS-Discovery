"""Recompute manuscript numerical source tables from frozen measurements and scores."""
from pathlib import Path
import json,subprocess,sys,csv
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
def main():
 out=R/'results/manuscript_tables';out.mkdir(parents=True,exist_ok=True)
 for script in ['Supplementary_Data_1/verify_data.py','Supplementary_Data_1/screening/verify_joint_selection.py','validation/NPJ_COMPUTATIONAL_VALIDATION/02_candidate_pool_sensitivity/verify_pool_results.py','validation/NPJ_BUDGET_DEPENDENT_VALIDATION/verify_budget.py','validation/NPJ_BUDGET_DEPENDENT_VALIDATION/16_MCDM_benchmarks/01_method_implementation/verify_methods.py']:
  subprocess.run([sys.executable,str(R/script)],cwd=R,check=True)
 records=pd.read_csv(R/'Supplementary_Data_1/screening/retention_records.csv')
 records.to_csv(out/'frozen_retention_records.csv',index=False)
 exact=R/'validation/NPJ_COMPUTATIONAL_VALIDATION/02_candidate_pool_sensitivity'
 d=pd.read_csv(exact/'exact_size_matched_rho_distribution.csv');s=json.loads((exact/'exact_summary.json').read_text())
 reference=s['restricted_backbone_rho'];frequency=d.loc[d.rho<=reference+1e-12,'pool_frequency'].sum()/d.pool_frequency.sum()
 pd.DataFrame([{'quantity':'size_matched_pools','recomputed':d.pool_frequency.sum()},{'quantity':'fraction_at_or_below_restricted_rho','recomputed':frequency}]).to_csv(out/'exhaustive_pool_verification.csv',index=False)
 print('Numerical table inputs written to',out.relative_to(R))
if __name__=='__main__':main()
