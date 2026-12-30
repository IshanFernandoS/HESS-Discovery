"""Retrospective baselines using the frozen HEC universe and reported retention endpoints."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,sys,itertools,hashlib,time,math
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr,kendalltau
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
DATA=Path(os.environ.get('HEC_DATA1_SCREENING',str(PROJECT/'reproducibility/source_data/Supplementary_Data_1/screening')))
CUTS=np.linspace(.05,.50,40);F0=.075625
def qr(x):return (rankdata(-np.round(np.asarray(x),8),method='average')-.5)/len(x)
def seq(a,b):
    count=np.zeros(len(a));sizes=[];q=qr(a)
    for cut in CUTS:
        idx=np.flatnonzero(q<=cut);numbers=np.zeros(40)
        if len(idx):
            flags=qr(b[idx])[:,None]<=CUTS
            count[idx]+=flags.sum(1);numbers=flags.sum(0)
        sizes.extend(numbers)
    return (count/1600-F0)/(1-F0),np.array(sizes)
def build_methods():
    p=pd.read_csv(DATA/'frozen_scores_3301.csv',float_precision='round_trip')
    out=p[['Composition','n_metals']].copy()
    for name,col in [('Raw EFA','EFA_raw'),('EFA percentile','EFA_percentile'),('Basin support','B_raw'),('Basin percentile','Filter1_percentile'),('Joint index','sequential_index'),('EFA threshold frequency','EFA_threshold_frequency'),('EFA matched-budget frequency','EFA_matched_budget_raw_frequency'),('Basin threshold frequency','Filter1_threshold_frequency')]:out[name]=p[col]
    b,e=p.Filter1_percentile.to_numpy(),p.EFA_percentile.to_numpy()
    out['Arithmetic mean']=(b+e)/2
    out['Minimum percentile']=np.minimum(b,e)
    maxerr=[];budgetrows=[]
    for n,g in p.groupby('n_metals'):
        ix=g.index;qB=qr(g.B_raw);qE=qr(g.EFA_raw)
        np.testing.assert_allclose(1-qB,g.Filter1_percentile,rtol=0,atol=1e-12)
        np.testing.assert_allclose(1-qE,g.EFA_percentile,rtol=0,atol=1e-12)
        I,sizes=seq(g.B_raw.to_numpy(),g.EFA_raw.to_numpy());maxerr.extend(I-g.sequential_index.to_numpy())
        reversedI,rev_sizes=seq(g.EFA_raw.to_numpy(),g.B_raw.to_numpy());out.loc[ix,'Reversed sequence']=reversedI
        out.loc[ix,'Simultaneous intersection']=(np.mean(qB[:,None]<=CUTS,axis=1)*np.mean(qE[:,None]<=CUTS,axis=1)-F0)/(1-F0)
        keep=qB<=.30;sel=np.zeros(len(g),bool);sel[keep]=qr(g.EFA_raw.to_numpy()[keep])<=.50
        out.loc[ix,'Original fixed 0.30 0.50']=sel.astype(float)
        for a,t,k in zip(np.repeat(CUTS,40),np.tile(CUTS,40),sizes):budgetrows.append(dict(order=n,alpha=a,eta=t,original_budget=k))
    err=np.array(maxerr);assert np.max(abs(err))<2e-12
    recon=dict(n_candidates=len(p),max_absolute_error=float(abs(err).max()),mean_absolute_error=float(abs(err).mean()),mismatches_at_2e_minus12=int((abs(err)>2e-12).sum()))
    for col in p:
        if col.startswith('negative_') or col in ['simple_chemistry','Y_absence']:out[col]=p[col]
    out=out[['Composition', 'n_metals', 'Raw EFA', 'EFA percentile', 'Basin support', 'Basin percentile', 'Joint index', 'EFA threshold frequency', 'EFA matched-budget frequency', 'Basin threshold frequency', 'Arithmetic mean',  'Minimum percentile', 'Reversed sequence', 'Simultaneous intersection', 'Original fixed 0.30 0.50', 'negative_radius_mismatch', 'negative_radius_ratio', 'negative_max_radius_mismatch', 'negative_average_enthalpy', 'negative_formation_gap', 'negative_CFDI', 'negative_weakest_enthalpy', 'simple_chemistry', 'Y_absence']]
    out.to_csv(ROOT/'candidate_scores.csv',index=False,float_format='%.17g')
    pd.DataFrame(budgetrows).to_csv(ROOT/'original_budgets.csv',index=False)
    (ROOT/'reproduction.json').write_text(json.dumps(recon,indent=2))
    eq={'simultaneous intersection C3 and C6':'same independent ranks and 1600-event indicator sum','EFA raw and EFA percentile within order':'same rank unless eight-decimal rounding alters a raw near tie','fixed original and original 0.30 0.50':'same binary selector'}
    (ROOT/'equivalences.json').write_text(json.dumps(eq,indent=2));return p,out



def main():
    _, actual=build_methods()
    expected=pd.read_csv(DATA.parent/'analyses/screening_comparisons/baseline_method_scores.csv',float_precision='round_trip')
    np.testing.assert_array_equal(actual.Composition,expected.Composition)
    columns=expected.columns.difference(['Composition'])
    np.testing.assert_allclose(actual[columns],expected[columns],rtol=0,atol=2e-12)
    print('Verified all retained baseline vectors for 3,301 candidates.')

if __name__=='__main__':main()
