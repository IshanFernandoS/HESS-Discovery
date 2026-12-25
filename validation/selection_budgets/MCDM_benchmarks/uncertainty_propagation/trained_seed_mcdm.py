"""Reuse twenty frozen HEC5-only prediction sets with full-order MCDM normalization."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parent;OUT=BASE/'06_uncertainty_propagation'
sys.path.insert(0,str(ROOT/'08_uncertainty_and_robustness'))
from source_inputs.load_inputs import pool
from source_inputs.propagate_scores import calc_draws
from scipy.stats import rankdata
import fast_mcdm
def main():
 master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv');full=pool()
 file=ROOT/'08_uncertainty_and_robustness/source_inputs/trained_full_pool_predictions.csv.gz'
 if not file.exists():
  old=ROOT.parent/'NPJ_COMPUTATIONAL_VALIDATION/04_hec5_only_gnn/task2/rescreen_all_compositions.csv.gz'
  d=pd.read_csv(old,dtype={'seed':str},float_precision='round_trip')
  d=d[d.filter1.eq('original')&d.arm.isin(['A','B'])&~d.seed.isin(['ensemble','deployed'])]
  d[['Composition','arm','seed','EFA','joint_index']].to_csv(file,index=False)
 d=pd.read_csv(file,dtype={'seed':str},float_precision='round_trip')
 with np.load(OUT/'EFA_only_equal_weights_measured_scores.npz',allow_pickle=False) as z:methods=z['methods'].tolist();det=z['deterministic']
 for arm,h in d.groupby('arm'):
  seeds=sorted(h.seed.unique(),key=int);a=np.empty((len(seeds),len(methods),len(master)))
  assert len(seeds)==10
  for draw,seed in enumerate(seeds):
   tab=h[h.seed.eq(seed)].set_index('Composition').loc[full.Composition]
   for order,g in full.groupby('n_metals'):
    ids=master.index[master.n_metals.eq(order)].to_numpy()
    if not len(ids):continue
    pos=pd.Index(g.Composition).get_indexer(master.loc[ids,'Composition'])
    e=tab.EFA.to_numpy()[g.index];pE=1-(rankdata(-np.round(e,8),method='average')-.5)/len(g)
    s,_=fast_mcdm.scores(np.c_[g.Filter1_percentile,pE]);prop=calc_draws(g.B_raw.to_numpy(),e[None,:])[0]
    np.testing.assert_allclose(prop[:,1],tab.joint_index.to_numpy()[g.index],rtol=0,atol=1e-7)
    for j,name in enumerate(methods):
     if name in s:v=np.round(s[name],12)
     elif name=='Joint index':v=prop[:,1]
     elif name=='Reversed sequence':v=prop[:,2]
     elif name=='Simultaneous intersection':v=prop[:,3]
     elif name=='Raw EFA':v=e
     elif name=='EFA percentile':v=pE
     elif name=='Basin support':v=g.B_raw.to_numpy()
     elif name=='Basin percentile':v=g.Filter1_percentile.to_numpy()
     elif name=='EFA matched-budget frequency':v=prop[:,4]
     elif name=='EFA threshold frequency':v=prop[:,7]
     elif name=='Joint order-mixture':
      ji=(np.rint((prop[:,1].astype(float)*.924375+.075625)*1600)/1600-.075625)/.924375
      ri=(np.rint((prop[:,2].astype(float)*.924375+.075625)*1600)/1600-.075625)/.924375
      v=np.round((ji+ri)/2,12)
     else:raise KeyError(name)
     a[draw,j,ids]=v[pos]
  np.savez_compressed(OUT/f'independent_training_{arm}_measured_scores.npz',scores=a,methods=np.array(methods),record_ids=master.record_id.to_numpy(str),deterministic=det,seeds=np.array(seeds))
  print('Prepared independent training arm',arm,'seeds',len(seeds),flush=True)
if __name__=='__main__':main()
