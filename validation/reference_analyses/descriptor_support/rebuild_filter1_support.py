"""Rebuild Filter-1 support B for all 3,301 candidates and export the descriptor-support source data.

Support is recomputed from the stored Gaussian-mixture responsibilities and the
45 phase labels (35 single-phase, 10 multiphase), mapped through each of the
eight descriptors (20 quantile bins, three-bin smoothing) and averaged. The
result must equal the stored B to eight decimals for every candidate. The
script then exports raw descriptors, support terms, scores and measured
outcomes for the 11 chemistries with retention data (12 reports).

Usage: python analyses/descriptor_support/rebuild_filter1_support.py
Output: analyses/descriptor_support/reproduced/
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCREENING = ROOT / 'screening'
INPUT = HERE / 'inputs'
OUT = HERE / 'reproduced'
ORDER = ['HEC9 Re','HEC9 Sc','HEC9 Y','HEC10 Re+Sc','HEC10 Re+Y','HEC10 Sc+Y',
         'Wang20 no Cr','Wang20 CrMo','Wang20 CrW','Kong25','Wang22']
IDS = ['H9-Re','H9-Sc','H9-Y','H10-ReSc','H10-ReY','H10-ScY',
       'W20-noCr','W20-CrMo','W20-CrW','K25/S23','W22']
def main():
    OUT.mkdir(exist_ok=True)
    schema = json.loads((INPUT/'descriptor_schema.json').read_text(encoding='utf-8'))
    features = [f['feature_key'] for f in schema]
    data = pd.read_csv(INPUT/'descriptor_inputs.csv',float_precision='round_trip')
    stored = pd.read_csv(INPUT/'descriptor_support_stored.csv',float_precision='round_trip').set_index('Composition').loc[data.Composition]
    pool = pd.read_csv(SCREENING/'frozen_scores_3301.csv',float_precision='round_trip').set_index('Composition').loc[data.Composition]
    records = pd.read_csv(SCREENING/'retention_records.csv',float_precision='round_trip').set_index('sample')
    classical = pd.read_csv(SCREENING/'classical_chemistry_features.csv',float_precision='round_trip').set_index('Composition')
    with np.load(INPUT/'gmm_responsibilities.npz',allow_pickle=False) as source:
        R = source['responsibilities']
        np.testing.assert_array_equal(source['compositions'],data.Composition.to_numpy(str))
    labels = data.Exp_Phase.to_numpy(float)
    assert R.shape==(3301,28) and (labels==1).sum()==35 and (labels==0).sum()==10
    soft = R @ ((R[labels==1].sum(axis=0)+1)/(R[labels==1].sum(axis=0)+R[labels==0].sum(axis=0)+2))
    terms=[]; norm_checks=[]
    for spec in schema:
        x=data[spec['feature_key']].to_numpy()
        raw=data[spec['raw_column']].to_numpy()
        oriented=spec['orientation']*raw
        normalized=(oriented-oriented.min())/(oriented.max()-oriented.min())
        norm_checks.append(float(np.abs(normalized-x).max()))
        assert norm_checks[-1]<1e-15
        bins=pd.qcut(x,q=20,duplicates='drop',labels=False)
        occupied=np.unique(bins)
        bin_means=np.array([soft[bins==j].mean() for j in occupied])
        smoothed=pd.Series(bin_means).rolling(3,center=True,min_periods=1).mean().to_numpy()
        terms.append(smoothed[np.searchsorted(occupied,bins)])
    E=np.array(terms).T
    np.testing.assert_allclose(E,stored[['evidence__'+f for f in features]],rtol=0,atol=1e-15)
    B=np.round(E.mean(axis=1),8)
    np.testing.assert_array_equal(B,stored.Basin_score.to_numpy())
    np.testing.assert_array_equal(B,pool.B_raw.to_numpy())
    columns=[]; support=[]; rawrows=[]; diagrows=[]
    for col,(sample,cid) in enumerate(zip(ORDER,IDS)):
        context=records.loc[sample]
        comp=context.Composition
        idx=int(np.flatnonzero(data.Composition.eq(comp))[0])
        scores=pool.loc[comp]
        is_new=col<6
        columns.append({'column':col,'column_id':cid,'sample':sample,'composition':comp,
          'n_metals':int(data.iloc[idx].n_metals),'cohort':'new' if is_new else 'literature',
          'filter1_B':scores.B_raw,'predicted_EFA':scores.EFA_raw,'selection_index':scores.sequential_index,
          'Filter1_percentile':scores.Filter1_percentile,'EFA_percentile':scores.EFA_percentile,
          'support_mean_unrounded':E[idx].mean(),'reports':'Kong25;Su23' if sample=='Kong25' else sample})
        rawrow={'column':col,'column_id':cid,'sample':sample,'composition':comp}
        for j,spec in enumerate(schema):
            row={'column':col,'column_id':cid,'sample':sample,'composition':comp,**spec,
              'raw_value':data.iloc[idx][spec['raw_column']],
              'normalized_model_input':data.iloc[idx][spec['feature_key']],
              'descriptor_support':E[idx,j]}
            if spec['feature_key']=='norm_ca':row['descriptor']='Carbon-affinity proxy'
            support.append(row)
            rawrow[spec['feature_key']+'_raw']=row['raw_value']
            rawrow[spec['feature_key']+'_normalized']=row['normalized_model_input']
        rawrows.append(rawrow)
        c=classical.loc[comp]
        diagrows.append({'column_id':cid,'composition':comp,**{k:c[k] for k in ['delta_r_percent','radius_ratio','max_pair_radius_mismatch','simple_classical_chemistry_score','Y_absent']}})
    outcomes=[]
    for col,sample in enumerate(ORDER):
        for report in (['Kong25','Su23'] if sample=='Kong25' else [sample]):
            r=records.loc[report]
            is_new=col<6
            nb=is_new and bool(r.Y_present)
            outcomes.append({'column':col,'column_id':IDS[col],'record_id':report,'composition':r.Composition,
              'cohort':'new' if is_new else 'literature','source':r.source,'doi':r.doi,
              'matrix_ratio':r.r_min,'reported_spread':r.r_min_reported_yerror,
              'spread_definition':r.r_min_uncertainty_definition,'endpoint_classification':r.endpoint_classification,
              'sampling_scope':r.retention_scope,'near_background_Y':nb,'approximate':report=='Wang22',
              'calibration_overlap':bool(r.calibration_overlap),
              'source_access_limitation':'',
              'near_background_convention':r.near_background_convention})
    frames={'support':pd.DataFrame(support),'scores':pd.DataFrame(columns),'outcomes':pd.DataFrame(outcomes),
            'raw_descriptors':pd.DataFrame(rawrows),'external_diagnostics':pd.DataFrame(diagrows)}
    assert len(frames['support'])==88 and len(frames['scores'])==11 and len(frames['outcomes'])==12
    assert frames['outcomes'].composition.nunique()==11
    assert frames['support'].descriptor_support.between(.45,.70).all()
    np.testing.assert_array_equal(np.round(E.mean(axis=1),8),pool.B_raw)
    for name,frame in frames.items():frame.to_csv(OUT/f'{name}.csv',index=False)
    print(json.dumps({'all_3301_B_reproduced_to_8_decimals':True,'phase_labels':{'single_phase':35,'multiphase':10},
                      'support_cells':len(frames['support']),'chemistries':len(frames['scores']),'reports':len(frames['outcomes']),
                      'selected_support_range':[float(frames['support'].descriptor_support.min()),float(frames['support'].descriptor_support.max())]},indent=2))


if __name__=='__main__':main()
