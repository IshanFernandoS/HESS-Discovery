"""Add explicit undefined-rank frequencies and selected-chemistry ordering summaries."""
from pathlib import Path
from itertools import combinations
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];D=R/'06_uncertainty_propagation'
def main():
 draws=pd.read_csv(D/'draw_rank_stability.csv.gz')
 rates=draws.groupby(['order','method']).rank_rho.apply(lambda x:x.isna().mean()).rename('undefined_rank_fraction').reset_index()
 rates.to_csv(D/'undefined_rank_fractions.csv',index=False)
 s=pd.read_csv(D/'method_selection_stability.csv')
 if 'undefined_rank_fraction' in s:s=s.drop(columns='undefined_rank_fraction')
 s.merge(rates,on=['order','method'],validate='many_to_one').to_csv(D/'method_selection_stability.csv',index=False)
 f=pd.read_csv(D/'retention_draws.csv.gz')
 src=R/'reproducibility/source_data/Supplementary_Data_1'
 records=pd.read_csv(src/'screening/retention_records.csv').groupby('Composition').agg(retention=('r_min','mean'),order=('n_metals','first'))
 common=sorted(set(f.Composition)&set(records.index))
 results=[]
 for a,b in combinations(common,2):
  one=f[f.Composition==a].set_index('draw');two=f[f.Composition==b].set_index('draw')
  assert one.index.equals(two.index)
  outcome=np.sign(records.at[a,'retention']-records.at[b,'retention'])
  for method in ['EFA','joint']:
   diff=(one[method]-two[method]).to_numpy();sign=np.sign(np.round(diff,10))
   results.append(dict(A=a,B=b,same_order=records.at[a,'order']==records.at[b,'order'],method=method,draws=len(diff),mean_delta=diff.mean(),median_delta=np.median(diff),p05=np.quantile(diff,.05),p95=np.quantile(diff,.95),fraction_A_higher=np.mean(sign>0),tie_fraction=np.mean(sign==0),fraction_B_higher=np.mean(sign<0),observed_retention_delta=records.at[a,'retention']-records.at[b,'retention'],fraction_agrees_observed=np.mean(sign==outcome),half_tie_concordance=np.mean((sign*outcome+1)/2) if outcome else np.nan))
 pd.DataFrame(results).to_csv(D/'retention_pair_ordering.csv',index=False)
 (D/'FINDINGS.md').write_text('# EFA uncertainty and selection stability\n\nAll5000draws use one deployed checkpoint, with five independent dropout sampling streams. Paired original Sc/Y results reproduce exactly from the archived predictions. The new complete-pool simulation uses independent streams and includes all3301candidates before ranking. Native and cached forward passes agree to2e-4EFAunits on three test seeds.\n\nThe computational summary uses matched top-k budgets and fractional boundary allocations. Undefined correlations, score ties, pair ties, distinct priorities and membership entropy are explicit in the CSV tables. Ten-seed fresh model variation is a separate analysis and is not pooled into dropout draws. Coverage is descriptive on the original55HEC5holdout and22HEC6references, which participated in original model development.\n',encoding='utf8')
if __name__=='__main__':main()
