"""Check deposited input identities and independently reconstructed expectations."""
from pathlib import Path
import hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]

def main():
 manifest=pd.read_csv(R/'01_input_inventory/original_method_and_benchmark_manifest.csv')
 for r in manifest.itertuples():assert hashlib.sha256((R/r.copy_relative_path).read_bytes()).hexdigest()==r.sha256
 cases=pd.read_csv(R/'01_input_inventory/scenarios.csv');defs=pd.read_csv(R/'01_input_inventory/method_definitions.csv');rows=[]
 for co,old in [('A_nine','complete_vector_9'),('B_Yfree_six','Y_free_complete_6'),('C_new_six','new_6')]:
  case=cases[(cases.cohort==co)&cases.omitted.eq('NONE')&cases['mode'].eq('numerical')].iloc[0];z=np.load(R/case.path);names=z['methods'].tolist()
  for e,ep in enumerate(['r_min','N_eff_over_n']):
   prior=np.load(R/f'00_audit/original_reference/16_MCDM_benchmarks/06_uncertainty_propagation/expected_EFA_only_equal_weights_{old}_{ep}.npz');methods=prior['methods'].tolist()
   for d in defs[defs.source.eq('mcdm')].itertuples():
    actual=z['metrics'][:,names.index(d.method),:,e,2];err=float(abs(actual-prior['expected'][:,methods.index(d.original_label),:actual.shape[1]]).max());assert err<3e-12;rows.append(dict(cohort=co,endpoint=ep,method=d.method,maximum_absolute_error=err))
 pd.DataFrame(rows).to_csv(R/'15_tests/bundled_reference_reproduction.csv',index=False)
 print('Verified',len(manifest),'deposited input files and',len(rows),'independently reconstructed draw-level outcome comparisons.')

if __name__=='__main__':main()
