"""Complete scalar-method rank correlations within each frozen cation order."""
from pathlib import Path
import pandas as pd
def main():
 p=Path(__file__).resolve().parent;s=pd.read_csv(p/'candidate_MCDM_scores.csv',float_precision='round_trip')
 for n,g in s.groupby('n_metals'):
  x=g.drop(columns=['Composition','n_metals']).round(8)
  for kind in ['spearman','kendall']:x.corr(method=kind).to_csv(p/('all_method_'+kind+'_HEC'+str(n)+'.csv'))
 print('All within-order method correlation matrices reproduced')
if __name__=='__main__':main()
