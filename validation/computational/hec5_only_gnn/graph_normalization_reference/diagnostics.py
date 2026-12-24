"""Run on archived data. No weight updates or external model evaluation."""
from pathlib import Path
from itertools import combinations
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
root = Path(__file__).resolve().parent
dest = root / "results"
dest.mkdir(exist_ok=True)
def inp(n):
    return pd.read_csv(root/"inputs"/(n+".csv"),float_precision="round_trip")
def out(n, rows):
    pd.DataFrame(rows).to_csv(dest/(n+".csv"),index=False,float_format="%.12g")
def metals(c):
    return set(re.findall("[A-Z][a-z]?", c.split(")")[0]))
def rho(x,y):
    if len(x)<2 or min(np.ptp(x),np.ptp(y))==0:return np.nan
    return spearmanr(x,y).statistic
F=inp("frozen_scores_3301").set_index("Composition")
F["minimum"]=F[["Filter1_percentile","EFA_percentile"]].min(axis=1)
F["product"]=F.Filter1_percentile*F.EFA_percentile
F["mean"]=(F.Filter1_percentile+F.EFA_percentile)/2
F["baseline_selected"]=F.reference_EFA_matched_probability.eq(1)
# MACE and CHGNet energies are paired on the same representative configuration.
X=inp("external_efa").set_index("composition")
E=inp("configuration_energies")
assert len(X)==50 and len(E)==10000 and len(F)==3301
assert E.groupby("composition").size().eq(200).all()
assert E.groupby("composition").configuration_id.nunique().eq(200).all()
assert E.lattice_parameter_A.eq(4.5).all() and E.sampling_weight.eq(1.).all()
models=["MACE","CHGNet"]
for m in models:
    e=E.groupby("composition")[m+"_energy_per_atom"]
    assert e.count().eq(200).all()
    np.testing.assert_allclose((1/e.std(ddof=1)).reindex(X.index),X[m+"_EFA"],rtol=1e-8,atol=1e-8)
np.testing.assert_allclose(F.loc[X.index,"EFA_raw"],X.GNN_EFA,atol=1e-5,rtol=0)
S=E.groupby("composition").sampling_seed.first()
assert S.is_unique
summary=[]; manifests=[]; orders=[]
for n in [9,10]:
    all_n=F[F.n_metals==n]
    avail=X[X.cation_order==n]
    yfree=~avail.index.map(lambda c: 'Y' in metals(c))
    assert set(avail.index)==set(inp('hec%d_validation_set'%n).composition)
    # Recompute the two component ranks within each subset. Also show
    # Spearman with the frozen full-set average ranks as a separate diagnostic.
    for label,g in [('all',avail),('excluding experimental focus',avail[~avail.focus_composition]),
                    ('Y-free',avail[yfree]),('Y-bearing',avail[~yfree])]:
        rankavg=(g.MACE_EFA.rank(ascending=False)+g.CHGNet_EFA.rank(ascending=False))/2
        if label=='all':
            np.testing.assert_allclose(g.external_consensus_rank,rankavg,atol=1e-9)
        summary.append(dict(order=n,subset=label,count=len(g),
            GNN_vs_MACE=rho(g.GNN_EFA,g.MACE_EFA),GNN_vs_CHGNet=rho(g.GNN_EFA,g.CHGNet_EFA),
            GNN_vs_reranked_consensus=rho(-g.GNN_EFA,rankavg),
            GNN_vs_frozen_full_consensus=rho(-g.GNN_EFA,g.external_consensus_rank)))
    eligible=all_n.loc[all_n.index.map(lambda c: 'Y' not in metals(c))].sort_index()
    # Keep all archived scores and ranks frozen. Append new row indices to the original seed series.
    start=len(avail)
    for c in eligible.index:
        old=c in avail.index
        seed=int(S.at[c]) if old else 42+1000*n+start
        if not old:start+=1
        manifests.append(dict(composition=c,cation_order=n,action="reuse" if old else "new",
                              sampling_seed=seed,configurations=200,lattice_A=4.5,
                              GNN_EFA=F.at[c,'EFA_raw'],joint_index=F.at[c,'sequential_index'],
                              frozen_filter_percentile=F.at[c,'Filter1_percentile'],
                              frozen_EFA_percentile=F.at[c,'EFA_percentile']))
    pairs=[]
    for c,d in combinations(eligible.sort_values('sequential_index',ascending=False).index,2):
        a,b=F.loc[c],F.loc[d]
        if len(metals(c)-metals(d))!=1 or (a.sequential_index-b.sequential_index)<1e-10:continue
        z=dict(order=n,A_joint_higher=c,B_joint_lower=d,A_only_element=next(iter(metals(c)-metals(d))),
               B_only_element=next(iter(metals(d)-metals(c))),
               A_joint=a.sequential_index,B_joint=b.sequential_index,
               opposed_at_fixed_budget=bool(a.reference_sequential_selected and not b.reference_sequential_selected
                                  and a.reference_EFA_matched_probability==0 and b.reference_EFA_matched_probability==1))
        for name in ['EFA_raw','Filter1_percentile','product','minimum','mean','negative_radius_mismatch']:
            z['A_minus_B_'+name]=a[name]-b[name]
        pairs.append(z)
    orders.extend(pairs)
M=pd.DataFrame(manifests)
assert len(M)==66 and M.composition.is_unique and M.sampling_seed.is_unique
assert M.groupby(['cation_order','action']).size().tolist()==[51,4,8,3]
assert not set(M.loc[M.action=='new','sampling_seed']) & set(S)
out("Y_free_manifest",M)
out("surrogate_ranks",summary)
out("one_substitution_pairs",orders)
D=pd.DataFrame(orders)
print('Model comparison');print(pd.DataFrame(summary).round(4).to_string(index=False))
print('Manifest');print(M.groupby(['cation_order','action']).size())
print('One-swap diagnostics')
for n,d in D.groupby('order'):
    mask=d.opposed_at_fixed_budget
    print(n,len(d),'fixed budget reversals',mask.sum())
    for k in ('product','minimum','mean','EFA_raw'):
        delta=d['A_minus_B_'+k]
        print(k,'total reversed',int((delta< -1e-10).sum()),'agree at fixed reversal',int((delta[mask]>1e-10).sum()))
    print('All three arithmetic rules favour B',int((d[['A_minus_B_'+k for k in ('product','minimum','mean')]]< -1e-10).all(axis=1).sum()))
cv=inp('hec6_nested_grouped_cv').query('row_type=="prediction"').copy()
assert len(cv)==cv.held_out_composition.nunique()==22
cv["Y"]=cv.held_out_composition.str.contains('Y')
cv["Sc"]=cv.held_out_composition.str.contains('Sc')
cv["Re"]=cv.held_out_composition.str.contains('Re')
cvr=[]
for label,h in [('all',cv)]+[(e+' '+flag,cv[cv[e]==value]) for e in ('Y','Sc','Re') for flag,value in [('absent',False),('present',True)]]:
    error=h.nested_predicted_EFA-h.reference_EFA
    cvr.append(dict(HEC6_subset=label,n=len(h),MAE=np.mean(abs(error)),mean_signed_error=error.mean(),
                    rho=rho(h.reference_EFA,h.nested_predicted_EFA)))
out('archived_HEC6_by_element',cvr)
print(pd.DataFrame(cvr).round(4).to_string(index=False))
# Configuration resampling, fixed compositions and fixed potentials.
# Independent resampling across compositions follows the distinct seeds.
rng=np.random.default_rng(20261220)
B=10000
boot={}
for c in sorted(X.index[X.cation_order.isin([9,10])]):
    eg=E[E.composition==c].sort_values("sampling_index")
    v=eg[[m+"_energy_per_atom" for m in models]].to_numpy()
    assert np.isfinite(v).all() and len(v)==200
    v-=v.mean(axis=0)
    # Vectorised multinomial form of resampling 200 configurations with replacement.
    weights=rng.multinomial(200,np.full(200,1/200.),size=B)
    sd=np.sqrt((weights@(v*v)-(weights@v)**2/200)/199)
    assert np.all(np.isfinite(sd)) and np.all(sd>0)
    boot[c]=1/sd
bootrows=[]
for n in (9,10):
    g=X[X.cation_order==n].sort_values('GNN_EFA',ascending=False)
    for a,b in combinations(g.index,2):
        diff=boot[a]-boot[b]
        record=dict(order=n,A_GNN_higher=a,B_GNN_lower=b,both_experimental=bool(g.at[a,'focus_composition'] and g.at[b,'focus_composition']),GNN_delta=g.at[a,'GNN_EFA']-g.at[b,'GNN_EFA'])
        for i,m in enumerate(models):
            q=np.percentile(diff[:,i],[2.5,50,97.5])
            record.update({m+'_original_delta':g.at[a,m+'_EFA']-g.at[b,m+'_EFA'],m+'_frac_A_above_B':(diff[:,i]>0).mean(),
                           m+'_delta_p025':q[0],m+'_delta_median':q[1],m+'_delta_p975':q[2]})
        record['both_frac_A_above_B']=np.all(diff>0,axis=1).mean()
        bootrows.append(record)
bt=pd.DataFrame(bootrows)
out("paired_configuration_resampling",bt)
print(bt[bt.both_experimental][['A_GNN_higher','B_GNN_lower','MACE_frac_A_above_B','CHGNet_frac_A_above_B','both_frac_A_above_B']].to_string(index=False))
