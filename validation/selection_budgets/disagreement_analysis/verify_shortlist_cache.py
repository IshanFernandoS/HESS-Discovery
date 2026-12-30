"""Compare a standalone regeneration to an external, preserved reference copy."""
from pathlib import Path
import argparse,hashlib,gzip,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];D=R/'09_disagreement_analysis'
NAMES=['computational_membership_stability.csv.gz','computational_shortlist_stability.csv','confident_computational_disagreements.csv','stable_disagreement_counts.csv']
def digest(path):
 data=gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes()
 return hashlib.sha256(data).hexdigest()
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('reference_directory',type=Path);args=parser.parse_args();records=[]
 for name in NAMES:
  old=args.reference_directory/name;new=D/name
  a=pd.read_csv(old,float_precision='round_trip');b=pd.read_csv(new,float_precision='round_trip')
  pd.testing.assert_frame_equal(a,b,check_exact=True)
  records.append(dict(file=name,rows=len(a),columns=len(a.columns),numerically_identical=True,reference_uncompressed_sha256=digest(old),standalone_uncompressed_sha256=digest(new),uncompressed_bytes_identical=digest(old)==digest(new)))
 inputs=R/'08_uncertainty_and_robustness/source_inputs';paths=[inputs/'load_inputs.py',inputs/'propagate_scores.py',inputs/'fixed_screen.py',inputs/'trained_full_pool_predictions.csv.gz',R/'01_screening_methods/candidate_scores.csv']
 report=dict(passed=True,comparison='Exact dataframe equality with float_precision=round_trip; gzip headers excluded from content hashes',scientific_results_changed=False,records=records,source_inputs={p.relative_to(R).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},raw_draw_manifest='08_uncertainty_and_robustness/source_inputs/input_hashes.json')
 (D/'standalone_refresh_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
