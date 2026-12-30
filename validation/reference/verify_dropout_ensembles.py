"""Verify the two archived dropout ensembles without conflating their seed scopes."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import rankdata
R=Path(__file__).resolve().parents[1];CUTS=np.linspace(.05,.5,40);F0=.075625
QUERIES={'I_HEC9_Sc':'(HfMoNbScTaTiVWZr)C9','I_HEC9_Y':'(HfMoNbTaTiVWYZr)C9','I_HEC10_ReSc':'(HfMoNbReScTaTiVWZr)C10','I_HEC10_ReY':'(HfMoNbReTaTiVWYZr)C10'}
def main():
 pool=pd.read_csv(R/'Supplementary_Data_1/screening/candidate_pool_scores.csv').set_index('Composition');old=[]
 data=R/'Supplementary_Data_1/analyses/gnn_dropout'
 stored=pd.read_csv(R/'Supplementary_Data_1/data/figure4/query_indices_by_pass.csv')
 efa=[]
 for seed in [42,123,2024,2025,2026]:
  with np.load(data/f'full_pool_draws_seed_{seed}.npz') as z:E=np.round(z['scores'].astype(float),8);names=z['compositions'].tolist();orders=z['orders']
  B=pool.loc[names,'Basin_score'].to_numpy();values={}
  for key,comp in QUERIES.items():
   n=int(comp.rsplit('C',1)[1]);ix=np.flatnonzero(orders==n);local=names.index(comp);qB=(rankdata(-np.round(B[ix],8),method='average')-.5)/len(ix);count=np.zeros(len(E))
   for cut in CUTS:
    keep=ix[qB<=cut]
    if local not in keep:continue
    target=E[:,local,None];above=(E[:,keep]>target).sum(1);tied=(E[:,keep]==target).sum(1);q=(above+tied/2)/len(keep);count+=(q[:,None]<=CUTS).sum(1)
   values[key]=(count/1600-F0)/(1-F0)
   actual=stored.loc[stored.seed==seed,key].to_numpy();np.testing.assert_allclose(values[key],actual,atol=2e-12,rtol=0)
  for label,a,b in [('HEC9','I_HEC9_Sc','I_HEC9_Y'),('HEC10','I_HEC10_ReSc','I_HEC10_ReY')]:
   delta=values[a]-values[b];old.append(dict(seed=seed,pair=label,positive=int((delta>1e-12).sum()),tied=int((abs(delta)<=1e-12).sum()),negative=int((delta< -1e-12).sum())))
 summary=pd.DataFrame(old).groupby('pair')[['positive','tied','negative']].sum()
 np.testing.assert_array_equal(summary.loc['HEC9'],[4683,39,278]);np.testing.assert_array_equal(summary.loc['HEC10'],[4654,11,335])
 out={'matched_pair_ensemble':{'orders':[9,10],'seeds':[42,123,2024,2025,2026],'sweeps':5000,'all_20000_query_indices_verified':True,'counts':summary.to_dict('index')},'all_order_shortlist_ensemble':{'orders':[5,6,7,8,9,10,11],'seeds':[11,23,42,71,101],'sweeps':5000},'interpretation':'Different seed/scope ensembles; paired results must not be substituted for all-order shortlist draws.'}
 (R/'docs/dropout_ensemble_provenance.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
