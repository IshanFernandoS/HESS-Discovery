"""Verify source-specific Guo matrix and Qin specimen contrasts without fitting."""
from pathlib import Path
import subprocess,sys,json
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];D=R/'validation/NPJ_PROCESSING_SENSITIVITY/04_within_chemistry_contrasts'
def main():
 subprocess.run([sys.executable,str(D/'run_contrasts.py')],cwd=R,check=True)
 d=pd.read_csv(D/'condition_endpoints_and_ratios.csv').set_index('record_id')
 for key,row in d.iterrows():
  v=np.array(list(json.loads(row.vector_json).values()),float);p=v/v.sum()
  np.testing.assert_allclose(row.r_min,len(v)*p.min(),atol=1e-12)
  np.testing.assert_allclose(row.N_eff_over_n,np.exp(-sum(p*np.log(p)))/len(p),atol=1e-12)
 q=d.loc[['Qin2022_HEC9','Qin2022_HEC9-5C','Qin2022_ht-HEC9','Qin2022_ht-HEC9-5C']]
 effect=q.r_min.iloc[3]-q.r_min.iloc[2]-q.r_min.iloc[1]+q.r_min.iloc[0]
 g=d.loc[d.index.str.startswith('Guo2023')]
 print(json.dumps({'Guo_matrix_range':float(g.r_min.max()-g.r_min.min()),'Qin_specimen_interaction':float(effect),'Qin_scope':'specimen-level; excluded from primary matrix cohort','replication':'No independent synthesis replication inferred'},indent=2))
if __name__=='__main__':main()
