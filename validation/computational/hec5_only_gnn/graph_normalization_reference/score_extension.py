"""Validate and score the Y-free extension, keeping the archived GNN fixed.

Example: python score_extension.py new_configuration_energies.csv --orders 10 --output trial10
Example: python score_extension.py new_configuration_energies.csv --orders 9 10 --output trial_all
Energy-table units are eV per atom. There is one row for each configuration and both models.
No trained model or simulation software is needed to run this scoring script.
"""
import argparse
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
root=Path(__file__).resolve().parent
energy_cols=['MACE_energy_per_atom','CHGNet_energy_per_atom']
required=['composition','cation_order','configuration_id','sampling_seed','sampling_index','atom_count',
          'lattice_parameter_A','sampling_weight']+energy_cols
def require(condition,msg):
    if not condition:raise ValueError(msg)
def load_csv(p):
    return pd.read_csv(p,float_precision='round_trip')
def check(table,expected):
    require(set(required)<=set(table.columns),'Check schema. Missing '+str(sorted(set(required)-set(table.columns))))
    require(table[required].notna().all().all(),'Unexpected missing input')
    require(set(table.composition)==set(expected.index),'Different chemistry list: '+str(set(expected.index)^set(table.composition)))
    require(expected.index.is_unique,'Duplicate composition in manifest')
    for c,g in table.groupby('composition'):
        row=expected.loc[c]
        tests=[(len(g)==200 and g.configuration_id.nunique()==200,'200 distinct configuration identifiers'),
               (set(g.sampling_index)==set(range(1,201)),'indices 1 to 200'),
               (g.sampling_seed.eq(row.sampling_seed).all(),'seed'),
               (g.atom_count.eq(2*row.cation_order).all(),'atom count'),
               (g.cation_order.eq(row.cation_order).all(),'cation order'),
               (g.lattice_parameter_A.eq(4.5).all() and g.sampling_weight.eq(1).all(),'lattice or weight'),
               (np.isfinite(g[energy_cols].to_numpy()).all(),'finite energies')]
        for name in ['MACE_error','CHGNet_error']:
            if name in g:tests.append((g[name].fillna('').astype(str).str.strip().eq('').all(),'model reported an error'))
        for ok,label in tests: require(ok,f'{c}: failed {label}')
def make_scores(table,manifest):
    check(table,manifest)
    result=manifest.copy()
    for m in ['MACE','CHGNet']:
        sigma=table.groupby('composition')[m+'_energy_per_atom'].std(ddof=1)
        require((sigma>0).all(),'zero spread')
        result[m+'_rep']=1/sigma
    return result
def stats(group):
    g=group.copy()
    g['consensus']=.5*(g.MACE_rep.rank()+g.CHGNet_rep.rank())
    result={}
    for col in ['MACE_rep','CHGNet_rep','consensus']:
        a,b=g.GNN_EFA.to_numpy(),g[col].to_numpy()
        result[col+'_rho']=spearmanr(a,b).statistic
        result[col+'_tau_b']=kendalltau(a,b).statistic
        credit=[np.sign((b[i]-b[j])*(a[i]-a[j]))*.5+.5 for i,j in combinations(range(len(a)),2)]
        result[col+'_pair_concordance']=np.mean(credit)
        result[col+'_tied_pairs']=sum(t==.5 for t in credit)
    return result
def summaries(rows):
    metrics=[]
    for n,g in rows.groupby('cation_order'):
        for s,u in [('all_Y_free',g),('new_only',g[g.action.eq('new')]),('archived_only',g[g.action.eq('reuse')])]:
            if len(u)>=3:
                metrics.append(dict(cation_order=n,subset=s,n=len(u),**stats(u)))
    return pd.DataFrame(metrics)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,nargs='?')
    parser.add_argument('--orders',nargs='+',type=int,choices=[9,10],default=[9,10])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    manifest=load_csv(root/'results/Y_free_manifest.csv').set_index('composition')
    old=load_csv(root/'inputs/configuration_energies.csv')
    archive=load_csv(root/'inputs/external_efa.csv').set_index('composition')
    m=manifest[manifest.cation_order.isin(args.orders)]
    ref=m[m.action.eq('reuse')]
    hist=old[old.composition.isin(ref.index)]
    scores=make_scores(hist,ref)
    for model in ['MACE','CHGNet']:
        np.testing.assert_allclose(scores[model+'_rep'],archive.loc[scores.index,model+'_EFA'],rtol=1e-8)
    if args.self_test:
        print('Archived Y-free data reproduced for',len(scores),'compositions.')
        print(summaries(scores).round(4).to_string(index=False))
        try:check(hist.iloc[1:],ref)
        except ValueError: print('Incomplete table rejected as expected.')
        else: raise AssertionError('Incomplete table passed')
        return
    if args.csv is None or args.output is None:parser.error('Supply the CSV and a new --output directory.')
    new=load_csv(args.csv)
    require(set(new.cation_order).issubset({9,10}),'Supply only new HEC9 and/or HEC10 rows.')
    new=new[new.cation_order.isin(args.orders)]
    check(new,m[m.action.eq('new')])
    combined=pd.concat([hist[required],new[required]],ignore_index=True)
    allscores=make_scores(combined,m)
    metrics=summaries(allscores)
    args.output.mkdir(parents=True,exist_ok=False)
    allscores.to_csv(args.output/'Y_free_scores.csv')
    metrics.to_csv(args.output/'Y_free_metrics.csv',index=False)
    print(metrics.round(4).to_string(index=False))
if __name__=='__main__': main()
