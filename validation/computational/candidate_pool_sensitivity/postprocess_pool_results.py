"""Additional descriptive summaries from completed pool runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr
from run_pool_analysis import HERE,DATA,cor6

def main():
    records=pd.read_csv(DATA/'retention_records.csv').query('this_work').sort_values(['n_metals','r_min'],ascending=[True,False])
    original=records.joint_index.to_numpy();y=records.r_min.to_numpy()
    rows=[];membership=[]
    for f in sorted(HERE.glob('random_*.csv.gz')):
        n9,n10=[int(x) for x in f.name.split('.')[0].split('_')[1:]]
        d=pd.read_csv(f);a=d[records['sample'].tolist()].to_numpy()
        for label,values in [('both_orders_reduced',a),('HEC9_only',np.c_[a[:,:3],np.tile(original[3:],(len(a),1))]),('HEC10_only',np.c_[np.tile(original[:3],(len(a),1)),a[:,3:]])]:
            # The saved scores are integer counts. Put the frozen reference on the same scale.
            if label!='both_orders_reduced':
                counts=np.round((original*(1-.075625)+.075625)*1600)
                if label=='HEC9_only':values[:,3:]=counts[3:]
                else:values[:,:3]=counts[:3]
            rho=np.array([cor6(v,y) for v in values]);valid=rho[np.isfinite(rho)]
            rows.append(dict(n9=n9,n10=n10,analysis=label,replicates=len(a),median=np.median(valid),p025=np.percentile(valid,2.5),p975=np.percentile(valid,97.5),undefined_fraction=1-len(valid)/len(rho)))
        # Top two of the six focus chemistries is a descriptive retained-focus ranking.
        for j,name in enumerate(records['sample']):
            q=np.array([rankdata(-v,method='average')[j] for v in a])
            membership.append(dict(n9=n9,n10=n10,sample=name,mean_rank=q.mean(),median_rank=np.median(q),top1_inclusive_fraction=np.mean(a[:,j]==a.max(1)),top2_inclusive_fraction=np.mean(a[:,j]>=np.sort(a,axis=1)[:,-2]),strict_pair_reversal_fraction=np.sum((a[:,j,None]-a)*(original[j]-original)<0)/(5*len(a)),pair_relation_change_fraction=np.sum(np.sign(a[:,j,None]-a)!=np.sign(original[j]-original))/(5*len(a)),zero_selections_fraction=np.mean(a[:,j]==0)))
    pd.DataFrame(rows).to_csv(HERE/'separate_order_reduction.csv',index=False)
    pd.DataFrame(membership).to_csv(HERE/'focus_priority_membership.csv',index=False)
    d=pd.read_csv(HERE/'all_order_pool_stability.csv');out=[]
    for (order,fraction),g in d.groupby(['order','fraction']):
        valid=g.rho.dropna()
        out.append(dict(order=order,fraction=fraction,size=int(g['size'].iloc[0]),replicates=len(g),defined_correlations=len(valid),undefined_fraction=1-len(valid)/len(g),median_rho=valid.median(),rho_p05=valid.quantile(.05),median_jaccard=g.jaccard.median(),jaccard_p05=g.jaccard.quantile(.05),median_zero_fraction=g.zero_fraction.median(),completely_zero_fraction=g.zero_fraction.eq(1).mean(),median_top_budget=g.top_budget.median(),median_top_recovery=g.top_recovery.median(),mean_abs_frequency_shift=g.mean_abs_frequency_shift.mean()))
    summary=pd.DataFrame(out)
    summary['descriptive_stability_criterion']=(summary.median_rho>=.9)&(summary.median_jaccard>=.8)&(summary.undefined_fraction<=.05)
    summary.to_csv(HERE/'all_order_pool_stability_summary.csv',index=False)
    grid=pd.read_csv(HERE/'restricted_backbone_grid_trace.csv')
    grid.groupby(['order','composition']).agg(filter1_included_alpha_count=('filter1_kept','sum'),joint_selection_count=('filter2_grid_inclusions','sum')).reset_index().to_csv(HERE/'restricted_inclusion_counts.csv',index=False)

if __name__=='__main__':main()
