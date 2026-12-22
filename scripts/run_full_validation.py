"""Execute archived validation protocols; training and new simulations are opt-in elsewhere."""
from pathlib import Path
import argparse,subprocess,sys,os,json,time
R=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--recompute',action='store_true');p.add_argument('--figures',action='store_true');a=p.parse_args()
 core='validation/NPJ_COMPUTATIONAL_VALIDATION/';budget='validation/NPJ_BUDGET_DEPENDENT_VALIDATION/';proc='validation/NPJ_PROCESSING_SENSITIVITY/'
 scripts=[]
 if a.recompute:scripts += ['scripts/verify_dropout_ensembles.py','scripts/verify_manuscript_numbers.py',core+'01_screening_baselines/run_baselines.py',core+'02_candidate_pool_sensitivity/run_pool_analysis.py',core+'02_candidate_pool_sensitivity/postprocess_pool_results.py',core+'05_filter1_benchmarks/run_phase.py',core+'05_filter1_benchmarks/finalize_phase.py',core+'06_uncertainty_propagation/analyse_draws.py',core+'06_uncertainty_propagation/postprocess_uncertainty.py',proc+'04_within_chemistry_contrasts/run_contrasts.py']
 if a.figures:scripts+=['scripts/reproduce_figures.py']
 scripts += ['scripts/verify_dropout_ensembles.py','scripts/verify_manuscript_numbers.py',core+'02_candidate_pool_sensitivity/verify_pool_results.py',core+'02_candidate_pool_sensitivity/verify_all_order_extension.py',budget+'verify_budget.py',budget+'08_uncertainty_and_robustness/verify_robustness.py',budget+'16_MCDM_benchmarks/01_method_implementation/verify_methods.py',budget+'16_MCDM_benchmarks/05_weight_sensitivity/verify_preferences.py',budget+'16_MCDM_benchmarks/06_uncertainty_propagation/verify_mcdm_uncertainty.py','scripts/verify_processing_contrasts.py','scripts/verify_table_S33.py']
 env=dict(os.environ,HEC_DATA1_SCREENING=str(R/'Supplementary_Data_1/screening'),NPJ_DATA1_SCREENING=str(R/'Supplementary_Data_1/screening'),HEC_DATA1_ROOT=str(R/'Supplementary_Data_1'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
 out=R/'results/release_verification';out.mkdir(parents=True,exist_ok=True);log=[]
 for s in scripts:
  start=time.perf_counter();p=subprocess.run([sys.executable,str(R/s)],cwd=R,env=env,text=True,encoding='utf8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
  log.append(dict(command=s,returncode=p.returncode,seconds=time.perf_counter()-start,output=p.stdout));(out/'validation_execution.json').write_text(json.dumps(log,indent=2))
  print(s,p.returncode,flush=True)
  if p.returncode:print(p.stdout);raise SystemExit(p.returncode)
if __name__=='__main__':main()
