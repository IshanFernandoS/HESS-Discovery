"""Full-order MCDM scores under paired EFA draws and explicit preference priors."""
from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
from scipy.stats import rankdata
import fast_mcdm
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parent;OLD=ROOT.parent/'NPJ_COMPUTATIONAL_VALIDATION'
sys.path.insert(0,str(BASE/'01_method_implementation'));import mcdm
OUT=BASE/'06_uncertainty_propagation';OUT.mkdir(exist_ok=True)
PRIORS={'Uniform':(1,1),'Beta22':(2,2),'Beta55':(5,5),'Beta52':(5,2),'Beta25':(2,5)}
EXTRA=['Joint index','Reversed sequence','Simultaneous intersection','Raw EFA','EFA percentile','Basin support','Basin percentile','EFA matched-budget frequency','EFA threshold frequency','Joint order-mixture']
def main():
 t=time.perf_counter();master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
 sys.path.insert(0,str(ROOT/'08_uncertainty_and_robustness'))
 from source_inputs.load_inputs import pool as load_pool,order_scores
 pool=load_pool()
 rng=np.random.default_rng(20261221)
 weights={'EFA_only_equal_weights':np.full(5000,.5)}
 for name,(a,b) in PRIORS.items():weights['combined_'+name]=rng.beta(a,b,5000)
 pd.DataFrame(weights).to_csv(OUT/'paired_preference_weights.csv',index=False)
 scalar_names=list(mcdm.scores(np.array([[.2,.8],[.7,.3],[.9,.6]])))
 names=scalar_names+EXTRA
 arrays={key:np.empty((5000,len(names),len(master))) for key in weights}
 criteria=np.empty((5000,len(master),2));det=np.empty((len(names),len(master)))
 for order,g in pool.groupby('n_metals',sort=True):
  ids=master.index[master.n_metals.eq(order)].to_numpy()
  if not len(ids):continue
  pos=pd.Index(g.Composition).get_indexer(master.loc[ids,'Composition']);assert (pos>=0).all()
  stored=order_scores(int(order))
  efa=np.asarray(stored[:,:,0],dtype=float)
  pB=g.Filter1_percentile.to_numpy()
  pE=1-(rankdata(-np.round(efa,8),axis=1,method='average')-.5)/len(g)
  criteria[:,ids,0]=pB[pos];criteria[:,ids,1]=pE[:,pos]
  xd=np.c_[pB,g.EFA_percentile.to_numpy()];sd=mcdm.scores(xd)
  for j,name in enumerate(scalar_names):det[j,ids]=np.round(sd[name][pos],12)
  # The original baseline/sequence deterministic scores come from the verified prior table.
  original=pd.read_csv(ROOT/'01_screening_methods/candidate_scores.csv',float_precision='round_trip').set_index('Composition').loc[g.Composition]
  for j,name in enumerate(EXTRA):
   if name=='Joint order-mixture':det[len(scalar_names)+j,ids]=(.5*original['Joint index']+.5*original['Reversed sequence']).to_numpy()[pos]
   else:det[len(scalar_names)+j,ids]=original[name].to_numpy()[pos]
  for draw in range(5000):
   x=np.c_[pB,pE[draw]]
   equal,invariants=fast_mcdm.scores(x)
   for source,w in weights.items():
    ww=w[draw];s=equal if source=='EFA_only_equal_weights' else fast_mcdm.scores(x,w=ww,base=invariants)[0]
    a=arrays[source]
    for j,name in enumerate(scalar_names):a[draw,j,ids]=np.round((s[name] if name in s else equal[name])[pos],12)
    precise_joint=(np.rint((stored[draw,:,1].astype(float)*.924375+.075625)*1600)/1600-.075625)/.924375
    precise_reverse=(np.rint((stored[draw,:,2].astype(float)*.924375+.075625)*1600)/1600-.075625)/.924375
    ext=[stored[draw,:,1],stored[draw,:,2],stored[draw,:,3],stored[draw,:,0],pE[draw],g.B_raw.to_numpy(),pB,stored[draw,:,4],stored[draw,:,7],np.round(ww*precise_joint+(1-ww)*precise_reverse,12)]
    for j,v in enumerate(ext):a[draw,len(scalar_names)+j,ids]=np.asarray(v)[pos]
   if draw%1000==999:print('order',int(order),'draws',draw+1,'seconds',round(time.perf_counter()-t,1),flush=True)
  # Incremental checkpointing prevents a scoring interruption from losing completed orders.
  np.savez_compressed(OUT/f'criterion_order{int(order)}.npz',values=criteria[:,ids],record_ids=master.loc[ids,'record_id'].to_numpy(str))
 np.savez_compressed(OUT/'criterion_draws.npz',values=criteria,record_ids=master.record_id.to_numpy(str))
 for source,a in arrays.items():
  assert np.isfinite(a).all(),source
  np.savez_compressed(OUT/(source+'_measured_scores.npz'),scores=a,methods=np.array(names),record_ids=master.record_id.to_numpy(str),deterministic=det)
 (OUT/'score_generation.json').write_text(json.dumps(dict(seed=20261221,draws=5000,methods=names,preference_priors=PRIORS,order_universes=[5,8,9,10],seconds=time.perf_counter()-t,criterion_definition='Full-order favorable percentiles; vector/ideal normalizations and Pareto depths recomputed on each complete order.',MCDM_tie_normalization='Round scalar MCDM methods and the exploratory order mixture to twelve decimals before allocation; frozen scientific controls retain their original genuine ties.',order_mixture='Exploratory w*B-first index +(1-w)*E-first index; original index retained as separate fixed-grid reference.'),indent=2))
 print('MCDM uncertainty scores complete',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
