"""Experimental budget variability across saved HEC5-only GNN fits, separately by arm."""
from pathlib import Path
import sys,time,json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from uncertainty_budgets import ROOT,OLD,OUT,METHODS,subset_mixture,subset_values,wquant
sys.path.insert(0,str(OLD/'06_uncertainty_propagation'))
from analyse_draws import calc_draws
def main():
    t=time.perf_counter()
    if all((OUT/f'trained_{arm}_observed_scores.npz').exists() for arm in 'AB'):
        from summarize_trained_cache import main as cached
        cached();return
    master=pd.read_csv(ROOT/'02_experimental_endpoints/master_observations.csv')
    frozen=pd.read_csv(OLD/'reproducibility/source_data/Supplementary_Data_1/screening/frozen_scores_3301.csv',float_precision='round_trip')
    file=OLD/'04_hec5_only_gnn/task2/rescreen_all_compositions.csv.gz'
    df=pd.read_csv(file,dtype={'seed':str},float_precision='round_trip')
    df=df[df.filter1.eq('original') & df.arm.isin(['A','B']) & ~df.seed.isin(['ensemble','deployed'])]
    nmodels=df.groupby(['arm','seed']).size();assert len(nmodels)==20 and nmodels.eq(3301).all()
    combined=[];paired=[]
    defs={'complete_vector_9':master.same_scope_complete_vector_available.astype(bool),'Y_free_complete_6':master.same_scope_complete_vector_available.astype(bool)&master.Y_present.eq(0),'new_6':master.this_work.astype(bool),'evenness_11':master.N_eff_over_n.notna(),'Y_free_evenness_8':master.N_eff_over_n.notna()&master.Y_present.eq(0)}
    for arm,h in df.groupby('arm'):
        seeds=sorted(h.seed.unique(),key=int);score=np.empty((len(seeds),len(METHODS),len(master)))
        for d,seed in enumerate(seeds):
            per=h[h.seed.eq(seed)].set_index('Composition').loc[frozen.Composition]
            for order,g in frozen.groupby('n_metals',sort=True):
                ids=master.index[master.n_metals.eq(order)].to_numpy()
                if not len(ids):continue
                pos=pd.Index(g.Composition).get_indexer(master.loc[ids,'Composition']);assert (pos>=0).all()
                efa=per.EFA.to_numpy()[g.index]
                s=calc_draws(g.B_raw.to_numpy(),efa[None,:])[0]
                np.testing.assert_allclose(s[:,1],per.joint_index.to_numpy()[g.index],rtol=0,atol=1e-7)
                for method in range(9):score[d,method,ids]=s[pos,method]
                score[d,9,ids]=1-(rankdata(-np.round(efa,8),method='average')-.5)[pos]/len(g)
                score[d,10,ids]=g.B_raw.to_numpy()[pos]
                score[d,11,ids]=g.Filter1_percentile.to_numpy()[pos]
        np.savez_compressed(OUT/f'trained_{arm}_observed_scores.npz',scores=score,seeds=np.array(seeds),methods=np.array(METHODS),record_ids=master.record_id.to_numpy(str))
        for name,use in defs.items():
            frame=master[use];ids=frame.index.to_numpy();n=len(frame)
            for endpoint in (['N_eff_over_n'] if name in ['evenness_11','Y_free_evenness_8'] else ['r_min','N_eff_over_n']):
                y=frame[endpoint].to_numpy(float);bits,card,values=subset_values(y)
                mix,expected=subset_mixture(score[:,:,ids],bits,card,values[:,0])
                np.savez_compressed(OUT/f'trained_{arm}_expected_{name}_{endpoint}.npz',expected=expected,seeds=np.array(seeds),methods=np.array(METHODS))
                for m,method in enumerate(METHODS):
                    for k in range(1,n+1):
                        masks=bits[card==k];w=mix[m,masks];np.testing.assert_allclose(w.sum(),1,atol=1e-12)
                        means=values[masks,0];oracle=np.sort(y)[-k:].mean();optimal=np.isclose(means,oracle,rtol=0,atol=1e-12)
                        bestmask=sum(1<<i for i,v in enumerate(y) if np.isclose(v,y.max(),rtol=0,atol=1e-12))
                        combined.append(dict(arm=arm,cohort=name,endpoint=endpoint,method=method,k=k,n=n,trained_seeds=len(seeds),expected_mean=float(w@means),expected_regret=float(w@(oracle-means)),optimal_shortlist_probability=float(w@optimal),zero_regret_probability=float(w@optimal),best_composition_probability=float(w@((masks&bestmask)!=0)),mean_performance_p05=wquant(means,w,.05),mean_performance_median=wquant(means,w,.5),mean_performance_p95=wquant(means,w,.95),uncertainty_source='independent_HEC5_training_seeds'))
                        if m!=1:
                            delta=expected[:,1,k-1]-expected[:,m,k-1]
                            paired.append(dict(arm=arm,cohort=name,endpoint=endpoint,comparator=method,k=k,n=n,seeds=len(seeds),mean_delta=float(delta.mean()),minimum_delta=float(delta.min()),maximum_delta=float(delta.max()),positive_seeds=int((delta>1e-12).sum()),equal_seeds=int((abs(delta)<=1e-12).sum()),negative_seeds=int((delta<-1e-12).sum())))
    pd.DataFrame(combined).to_csv(OUT/'trained_seed_budget_performance.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'trained_seed_paired_differences.csv',index=False)
    print('Independent seed results complete',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
