"""Pooled retention correlations under competitor-pool subsampling (Table 3).

For pool fractions 0.10-0.90, 500 paired draws keep every evaluated chemistry
in its cation-order pool and resample the remaining candidates; ranks are
recomputed within each draw while stored scores and the 40 x 40 grid stay
fixed. The same draws are used for the joint index and the EFA-only controls.
Seeds: 20261110 (HEC9/HEC10) and 20261315 (HEC5/HEC8).

Usage: python analyses/pooled_pool_sensitivity/reproduce_pooled_sensitivity.py
Output: analyses/pooled_pool_sensitivity/reproduced/ (each draw is checked
against paired_correlations_by_draw.csv).
"""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'reproduced'
OUT.mkdir(exist_ok=True)
pool=pd.read_csv(ROOT/'screening/candidate_pool_scores.csv')
records=pd.read_csv(ROOT/'screening/outputs/retention_per_record_baselines.csv')
assert len(pool)==3301 and len(records)==12
for n in [5,8,9,10]:assert len(pool.loc[pool.n_metals==n])=={5:792,8:495,9:220,10:66}[n]
CUTS=np.linspace(.05,.50,40);F0=.075625;SEED=20261110;NUM=500
shares=[.10,.25,.50,.75,.90,1.0]

def qmid(x):return (rankdata(-np.round(np.asarray(x,float),8),method='average')-.5)/len(x)

def joint_target(basin,efa,target_local):
    q=qmid(basin)
    passed=q[:,None]<=CUTS[None,:]
    m=passed.sum(0).astype(float)
    er=np.round(efa,8)
    et=er[target_local]
    greater=(er[None,:]>et[:,None]).astype(float)
    equal=(er[None,:]==et[:,None]).astype(float)
    numer=(greater+0.5*equal)@passed
    rank_p=np.divide(numer,m[None,:],out=np.full_like(numer,np.inf),where=m[None,:]>0)
    nsel=(rank_p[:,:,None]<=CUTS[None,None,:]).sum(2)
    return ((q[target_local,None]<=CUTS[None,:])*nsel).sum(1)/1600

orders={}
for n in [5,8,9,10]:
    g=pool.loc[pool.n_metals==n].reset_index(drop=True)
    s=records.loc[records.n_metals==n]
    lookup={name:i for i,name in enumerate(g.Composition)}
    comp=list(dict.fromkeys(s.Composition.tolist()))
    target=np.array([lookup[x] for x in comp],dtype=int)
    others=np.setdiff1d(np.arange(len(g)),target)
    orders[n]=dict(g=g,targets=target, comps=comp, others=others,
                   basin=g.Basin_score.to_numpy(float), efa=g.Predicted_EFA.to_numpy(float),
                   names_by_comp={v:v for v in comp})
    # full-pool baseline consistency
    actual=joint_target(orders[n]['basin'],orders[n]['efa'],target)
    expected=F0+(1-F0)*g.joint_index.iloc[target].to_numpy()
    assert np.allclose(actual,expected,atol=1e-12),('joint',n,max(abs(actual-expected)))
    p=1-qmid(orders[n]['efa'])
    expected_p=records.drop_duplicates('Composition').set_index('Composition').loc[comp,'EFA_percentile'].to_numpy()
    assert np.allclose(p[target],expected_p,atol=1e-12),('efa',n)

print('Validated 11 unique compositions: exact full-pool joint frequencies and EFA percentiles',flush=True)
newmask=records.source.eq('this work').to_numpy()
litmask=~newmask
cohorts={'New (6 specimens)':np.flatnonzero(newmask), 'Literature (6 reports; 5 chemistries)':np.flatnonzero(litmask),
         'Pooled (12 reports; 11 chemistries)':np.arange(len(records))}
# Keep record order stable and use source-defined literature retention numerical endpoint (0.1935 Su).
y=records.r_min.to_numpy()
ids=records[['sample','Composition','n_metals','source','r_min']].copy()
assert abs(float(ids.loc[ids['sample']=='Su23','r_min'].iloc[0])-.1935)<1e-10

rng_main=np.random.default_rng(SEED)
rng_lit=np.random.default_rng(SEED+205)
draw_rows=[]; freq_rows=[]
for share in shares:
    sizes={n:(max(len(d['targets']),int(np.rint(share*len(d['g'])))) if share<1 else len(d['g'])) for n,d in orders.items()}
    ndraw=NUM if share<1 else 1
    for draw in range(ndraw):
        compscores={}
        # Maintain exact RNG usage for original six-specimen HEC9+HEC10 subsets
        for n in [9,10,5,8]:
            d=orders[n];N=sizes[n];rng=rng_main if n in (9,10) else rng_lit
            if N==len(d['g']): ids_sub=np.arange(len(d['g']))
            else:
                other_sel=rng.choice(d['others'],size=N-len(d['targets']),replace=False)
                ids_sub=np.sort(np.concatenate([d['targets'],other_sel]))
            local=np.searchsorted(ids_sub,d['targets'])
            assert np.array_equal(ids_sub[local],d['targets'])
            f=joint_target(d['basin'][ids_sub],d['efa'][ids_sub],local)
            qe=qmid(d['efa'][ids_sub]);efa_pct=1-qe
            efafreq=(qe[:,None]<=CUTS[None,:]).mean(1)
            for comp,t,ff in zip(d['comps'],local,f):
                compscores[comp]=(ff,efa_pct[t],efafreq[t])
        X=np.array([compscores[c] for c in records.Composition])
        for k,(name,comp,n) in enumerate(zip(records['sample'],records.Composition,records.n_metals)):
            freq_rows.append((share,draw,name,comp,int(n),sizes[int(n)],X[k,0],X[k,1],X[k,2]))
        for cohort,ci in cohorts.items():
            rho=np.array([spearmanr(X[ci,k],y[ci]).statistic for k in range(3)])
            draw_rows.append(dict(share=share,draw=draw,cohort=cohort,
                                  rho_joint=rho[0],rho_efa_percentile=rho[1],rho_efa_own_frequency=rho[2],
                                  delta_joint_minus_efa=rho[0]-rho[1]))
    print(f'{int(share*100)}% done | '+', '.join(f'HEC{n}={sizes[n]}' for n in sorted(sizes)),flush=True)

bydraw=pd.DataFrame(draw_rows)
frequency=pd.DataFrame(freq_rows,columns=['share','draw','sample','Composition','order','pool_size','f_joint','efa_percentile','efa_own_frequency'])
bydraw.to_csv(OUT/'paired_correlations_by_draw.csv',index=False)
frequency.to_csv(OUT/'all_candidate_scores_by_draw.csv',index=False)
# Check each draw against the deposited results.
reference=pd.read_csv(HERE/'paired_correlations_by_draw.csv')
for col in ['rho_joint','rho_efa_percentile','rho_efa_own_frequency']:
    assert np.allclose(bydraw[col],reference[col],rtol=0,atol=1e-12),col
print('All per-draw correlations reproduce the deposited results',flush=True)
full=bydraw.loc[bydraw.share==1].set_index('cohort')
expect={'New (6 specimens)':(.9856107606091623,.942857142857143),
        'Literature (6 reports; 5 chemistries)':(.9856107606091623,.9856107606091623),
        'Pooled (12 reports; 11 chemistries)':(.910,.785)}
for cohort,(j,e) in expect.items():
   row=full.loc[cohort]
   assert abs(row.rho_joint-j)<.002, (cohort,'joint',row.rho_joint,j)
   assert abs(row.rho_efa_percentile-e)<.002, (cohort,'EFA',row.rho_efa_percentile,e)
print('Full-pool correlations match the reported values:',full[['rho_joint','rho_efa_percentile']],flush=True)

summary=[]
for (cohort,share),group in bydraw.groupby(['cohort','share'],sort=False):
    row={'cohort':cohort,'share':share,'draws':len(group)}
    for n in [5,8,9,10]:row[f'N_HEC{n}']=len(orders[n]['g']) if share==1 else int(np.rint(share*len(orders[n]['g'])))
    for k in ['rho_joint','rho_efa_percentile','rho_efa_own_frequency','delta_joint_minus_efa']:
        vals=group[k].to_numpy()
        for label,q in [('median',.5),('p05',.05),('p95',.95)]:row[f'{k}_{label}']=np.quantile(vals,q)
    d=group.delta_joint_minus_efa.to_numpy()
    row['win_fraction']=(d>1e-12).mean(); row['tie_fraction']=(np.abs(d)<=1e-12).mean();row['loss_fraction']=(d< -1e-12).mean()
    summary.append(row)
summary=pd.DataFrame(summary)
summary.to_csv(OUT/'summary.csv',index=False)

# The main-text table uses the EFA-only own-threshold frequency.
rows=[]
for (cohort,share),g in bydraw.groupby(['cohort','share'],sort=False):
    row=dict(cohort=cohort,share=share,draws=len(g))
    values_by_name={'rho_joint':g.rho_joint,
                    'rho_efa_own_frequency':g.rho_efa_own_frequency,
                    'delta_joint_minus_efa_own_frequency':g.rho_joint-g.rho_efa_own_frequency}
    for name,values in values_by_name.items():
        for label,q in [('median',.5),('p05',.05),('p95',.95)]:
            row[f'{name}_{label}']=np.quantile(values,q)
    delta=g.rho_joint-g.rho_efa_own_frequency
    row['joint_better_fraction']=np.mean(delta>1e-12)
    row['tie_fraction']=np.mean(abs(delta)<=1e-12)
    row['joint_lower_fraction']=np.mean(delta< -1e-12)
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT/'summary_own_frequency.csv',index=False)
print('Wrote reproduced per-draw data and both comparator summaries to',OUT)
