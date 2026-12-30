"""Fixed-chemistry source contrasts; observations are not independent trials."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib,itertools,shutil
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
NEW=HERE.parent
PROJECT=NEW.parent
OLD=PROJECT/'NPJ_EXTENDED_LITERATURE_VALIDATION'
INPUT=HERE/'source_inputs'

def endpoints(vector,nominal=None):
    metals=sorted(vector)
    x=np.array([vector[m] for m in metals],dtype=float)
    p=x/x.sum()
    target=np.array([nominal[m] for m in metals]) if nominal else np.full(len(metals),1/len(metals))
    ratios=p/target
    order=np.argsort(ratios,kind='stable')
    return dict(r_min=float(ratios.min()),N_eff_over_n=float(np.exp(-np.sum(p*np.log(p)))/len(p)),
                second_lowest_ratio=float(ratios[order[1]]),mean_two_lowest_ratio=float(ratios[order[:2]].mean()),
                total_variation=float(abs(p-target).sum()/2),rms_deviation=float(np.sqrt(np.mean((p-target)**2))),
                limiting_cation=metals[order[0]],second_lowest_cation=metals[order[1]],
                intended_metal_sum=float(x.sum()),**{'ratio_'+m:float(v) for m,v in zip(metals,ratios)},
                **{'fraction_'+m:float(v) for m,v in zip(metals,p)})

def main():
    INPUT.mkdir(exist_ok=True)
    sources={
      'group_A_records.json':OLD/'01_literature_verification/group_A/verified_records.json',
      'group_B_records.json':OLD/'01_literature_verification/group_B/verified_records.json',
      'frozen_scores.csv':OLD/'00_data_audit/original_method_scores.csv'}
    for filename,path in sources.items():
        if not (INPUT/filename).exists():shutil.copyfile(path,INPUT/filename)
    a=json.loads((INPUT/'group_A_records.json').read_text(encoding='utf8'))
    b=json.loads((INPUT/'group_B_records.json').read_text(encoding='utf8'))
    frozen=pd.read_csv(INPUT/'frozen_scores.csv',float_precision='round_trip').set_index('Composition')
    rows=[]
    guo_extra={
     'Guo2023_As_prepared':(1.95,.88,.69,.02),
     'Guo2023_HT2000_1':(4.03,1.98,6.60,1.44),
     'Guo2023_HT2100_1':(6.13,2.43,5.92,1.84),
     'Guo2023_HT2000_6':(7.64,2.32,9.45,.35),
     'Guo2023_HT2100_6':(10.38,3.28,8.00,.82)}
    phase_rows=[]
    for r in a:
        if not r['record_id'].startswith(('Guo2023','Qin2020')):continue
        intended={m:r['reported_values'][m] for m in r['nominal_fractions']}
        ep=endpoints(intended,r['nominal_fractions'])
        row=dict(record_id=r['record_id'],series='Guo2023' if r['record_id'].startswith('Guo') else 'Qin2020',
             Composition=r['Composition'],doi=r['doi'],measurement_scope=r['scope'],
             source_location=r['source_location'],**ep)
        if r['record_id'].startswith('Guo'):
            t=r['processing']['annealing_temperature_C'];h=r['processing']['annealing_dwell_h']
            row.update(anneal_C=t,anneal_h=h)
            phase=r['phase_fractions_Table3_percent']
            row.update(HEC_matrix_EBSD_area_percent=phase['HEC_matrix'],
                       oxide_EBSD_area_percent=phase['HfZr_oxide'],
                       pores_or_carbon_EBSD_area_percent=phase['pores_or_carbon'])
            gm,gs,por,ps=guo_extra[r['record_id']]
            row.update(grain_size_mean_um=gm,grain_size_reported_spread_um=gs,
                       bulk_porosity_percent=por,bulk_porosity_reported_spread_percent=ps,
                       pores_or_carbon_scope='pores+carbon' if t is None else 'pores',
                       microstructure_source='Guo2023 Tables2/3; bulk porosity versus EBSD area fraction are distinct bases')
        row['vector_json']=json.dumps(intended,sort_keys=True)
        row['unintended_species_json']=json.dumps({m:v for m,v in r['reported_values'].items() if m not in intended},sort_keys=True)
        row['uncertainty']='Reported cation plus/minus values; SD/SE and region count unresolved; no endpoint error propagated'
        rows.append(row)
    qphase={
      'Qin2022_HEC9':(2.84,'approximate numeric',.56,'approximate numeric'),
      'Qin2022_HEC9-5C':(1.73,'approximate numeric',5.32,'approximate numeric'),
      'Qin2022_ht-HEC9':(None,'<1vol%; upper bound only',None,'disappeared; detection limit unknown'),
      'Qin2022_ht-HEC9-5C':(None,'not detected; detection limit unknown',2.31,'approximate numeric')}
    for r in b:
        if not r['record_id'].startswith('Qin2022'):continue
        row=dict(record_id=r['record_id'],series='Qin2022',Composition=r['Composition'],doi=r['doi'],
             measurement_scope=r['measurement_scope'],source_location=r['source_locator'],
             preheat=int('ht-' in r['record_id']),extra_graphite=int('5C' in r['record_id']),
             **endpoints(r['reported_intended_metals_at_pct'],r['nominal_metal_fractions']))
        row.update(**{k+'_EDS_at_percent':v for k,v in r['reported_other_elements_at_pct'].items()})
        row['vector_json']=json.dumps(r['reported_intended_metals_at_pct'],sort_keys=True)
        row['uncertainty']='No vector uncertainty reported; no error bars inferred'
        ox,oxstatus,gr,grstatus=qphase[r['record_id']]
        phase_rows.append(dict(record_id=r['record_id'],oxide_volume_percent=ox,oxide_status=oxstatus,
              graphite_volume_percent=gr,graphite_status=grstatus,source='Qin2022 Sections3.1/3.3, XRD phase estimates',
              oxide_upper_bound=1 if r['record_id']=='Qin2022_ht-HEC9' else None,
              numeric_zero_substituted=False))
        rows.append(row)
    frame=pd.DataFrame(rows)
    for method in ['Joint index','Raw EFA','EFA percentile','Basin support']:
        frame[method]=frozen.loc[frame.Composition,method].to_numpy()
    frame['endpoint_normalization']='p_i=reported_i/sum(intended metals); ratio_i=p_i/nominal_i'
    frame.to_csv(HERE/'condition_endpoints_and_ratios.csv',index=False)
    pd.DataFrame(phase_rows).to_csv(HERE/'Qin2022_censored_phase_fractions.csv',index=False)
    assert len(frame)==10
    for name,g in frame.groupby('series'):
        if len(g)>1:
            assert g.Composition.nunique()==1
            for method in ['Joint index','Raw EFA','EFA percentile','Basin support']:
                assert g[method].nunique()==1
    metrics=['r_min','N_eff_over_n','second_lowest_ratio','mean_two_lowest_ratio','total_variation','rms_deviation']
    pairrows=[]
    for series in ['Guo2023','Qin2022']:
        g=frame[frame.series.eq(series)]
        numeric=[c for c in g if (c in metrics or c.startswith(('ratio_','fraction_')) or c.endswith('_EDS_at_percent')) and not g[c].isna().all()]
        if series=='Guo2023':numeric += ['HEC_matrix_EBSD_area_percent','oxide_EBSD_area_percent','pores_or_carbon_EBSD_area_percent','grain_size_mean_um','bulk_porosity_percent']
        for (_,r0),(_,r1) in itertools.combinations(g.iterrows(),2):
            for m in numeric:
                pairrows.append(dict(series=series,record_A=r0.record_id,record_B=r1.record_id,
                      metric=m,value_A=r0[m],value_B=r1[m],difference_B_minus_A=r1[m]-r0[m],
                      dependence='Same chemistry, same source; independent synthesis replication unknown',
                      scope=r0.measurement_scope,
                      comparison_caveat=('Baseline pores+carbon versus postanneal pores only' if m=='pores_or_carbon_EBSD_area_percent' and 'As_prepared' in r0.record_id else 'Descriptive; no causal inference')))
    pd.DataFrame(pairrows).to_csv(HERE/'all_within_source_condition_pairs.csv',index=False)
    ranges=[]
    for name,g in frame.groupby('series',sort=False):
        if len(g)<2:continue
        baseline=g.iloc[0]
        for metric in metrics+[c for c in g if c.startswith(('ratio_','fraction_')) and not g[c].isna().all()]:
            values=g[metric]
            ranges.append(dict(series=name,metric=metric,minimum=values.min(),maximum=values.max(),
               absolute_range=values.max()-values.min(),baseline_record=baseline.record_id,
               baseline_value=baseline[metric],records=len(g),unique_chemistries=1,
               limiting_cation_states=';'.join(sorted(set(g.limiting_cation))),
               scope=g.measurement_scope.iloc[0]))
    pd.DataFrame(ranges).to_csv(HERE/'within_chemistry_ranges.csv',index=False)
    baseline_deltas=[]
    for name,g in frame.groupby('series',sort=False):
        if len(g)<2:continue
        baseline=g.iloc[0]
        for _,r in g.iterrows():
            baseline_deltas.append(dict(series=name,record_id=r.record_id,baseline_record=baseline.record_id,
                delta_r_min=r.r_min-baseline.r_min,delta_N_eff_over_n=r.N_eff_over_n-baseline.N_eff_over_n,
                limiting_cation=r.limiting_cation,baseline_limiting_cation=baseline.limiting_cation,
                maximum_individual_fraction_change=max(abs(r[c]-baseline[c]) for c in g if c.startswith('fraction_') and not pd.isna(r[c])),
                frozen_I=r['Joint index']))
    pd.DataFrame(baseline_deltas).to_csv(HERE/'condition_changes_from_documented_baseline.csv',index=False)
    contrasts=[]
    def factorial(series,lookup,metrics,first_name,second_name):
        tab=frame.set_index('record_id',drop=False)
        x00,x01,x10,x11=[tab.loc[lookup[k]] for k in [(0,0),(0,1),(1,0),(1,1)]]
        labels=(['2100 minus 2000 C at 1 h','2100 minus 2000 C at 6 h',
                 '6 minus 1 h at 2000 C','6 minus 1 h at 2100 C'] if series=='Guo2023' else
                ['Preheat minus no preheat, without extra graphite','Preheat minus no preheat, with extra graphite',
                 'Extra graphite minus no extra graphite, without preheat','Extra graphite minus no extra graphite, with preheat'])
        patterns=[(labels[0],x10,x00),(labels[1],x11,x01),(labels[2],x01,x00),(labels[3],x11,x10)]
        for m in metrics:
            for label,high,low in patterns:
                contrasts.append(dict(series=series,metric=m,contrast=label,value=high[m]-low[m],
                   formula=f'{high.record_id} minus {low.record_id}',
                   replication='No independent synthesis replication established; arithmetic contrast only'))
            contrasts.append(dict(series=series,metric=m,contrast='Difference in differences',
                value=x11[m]-x10[m]-x01[m]+x00[m],
                formula=f'{x11.record_id} - {x10.record_id} - {x01.record_id} + {x00.record_id}',
                replication='No independent synthesis replication established; no interaction p-value'))
    guo=frame[frame.series.eq('Guo2023')]
    gm=metrics+[c for c in guo if c.startswith('ratio_') and not guo[c].isna().all()]
    gm+=['HEC_matrix_EBSD_area_percent','oxide_EBSD_area_percent','pores_or_carbon_EBSD_area_percent','grain_size_mean_um','bulk_porosity_percent']
    factorial('Guo2023',{(0,0):'Guo2023_HT2000_1',(0,1):'Guo2023_HT2000_6',
              (1,0):'Guo2023_HT2100_1',(1,1):'Guo2023_HT2100_6'},gm,'temperature2100vs2000','time6hvs1h')
    qin=frame[frame.series.eq('Qin2022')]
    qm=metrics+[c for c in qin if c.startswith('ratio_') and not qin[c].isna().all()]+['C_EDS_at_percent','O_EDS_at_percent']
    factorial('Qin2022',{(0,0):'Qin2022_HEC9',(0,1):'Qin2022_HEC9-5C',
              (1,0):'Qin2022_ht-HEC9',(1,1):'Qin2022_ht-HEC9-5C'},qm,'preheat','extra_graphite')
    pd.DataFrame(contrasts).to_csv(HERE/'factorial_descriptive_contrasts.csv',index=False)
    # LECO powder oxygen and XRD phase fractions retain different units/scopes.
    external=[
      dict(record='Initial mixed carbide feed',measurement='LECO powder oxygen',value=2.58,unit='wt.%',status='reported',scope='Mixed carbide feed; separate 5C-specific initial oxygen not established'),
      dict(record='ht without extra graphite',measurement='LECO powder oxygen',value=.66,unit='wt.%',status='reported',scope='Heat-treated powder'),
      dict(record='ht with extra graphite',measurement='LECO powder oxygen',value=.16,unit='wt.%',status='reported',scope='Heat-treated powder'),
      dict(record='Qin2022_HEC9-5C minus HEC9',measurement='XRD oxide fraction contrast',value=1.73-2.84,unit='volume percentage points',status='derived',scope='Approximate numeric XRD estimates'),
      dict(record='Qin2022_HEC9-5C minus HEC9',measurement='XRD graphite fraction contrast',value=5.32-.56,unit='volume percentage points',status='derived',scope='Approximate numeric XRD estimates'),
      dict(record='Qin2022_ht-HEC9-5C minus HEC9-5C',measurement='XRD graphite fraction contrast',value=2.31-5.32,unit='volume percentage points',status='derived',scope='Approximate numeric XRD estimates')]
    for r in external:r['doi']='10.1007/s40145-022-0594-2';r['source_location']='Qin2022 Sections3.1/3.3; Tables1/3 distinguish specimen EDS'
    pd.DataFrame(external).to_csv(HERE/'separate_oxygen_and_phase_bases.csv',index=False)
    cross=frame[frame.record_id.isin(['Guo2023_As_prepared','Qin2020_HEC'])].copy()
    cross['dependence']='Same nominal chemistry across sources; process, laboratory and W contamination confounded'
    cross.to_csv(HERE/'unmatched_cross_study_same_chemistry.csv',index=False)
    scopes=[dict(contrast='Guo annealing',level='within-study same chemistry',records=5,chemistries=1,independent_synthesis_replicates=None),
       dict(contrast='Qin2022 heat x graphite',level='within-study same chemistry; specimen EDS',records=4,chemistries=1,independent_synthesis_replicates=None),
       dict(contrast='Guo versus Qin2020',level='cross-study same chemistry; unmatched processing',records=2,chemistries=1,independent_synthesis_replicates=None),
       dict(contrast='Poetschke core versus rim',level='within-specimen regions; not treatment contrast',records=2,chemistries=1,independent_synthesis_replicates=None),
       dict(contrast='Buravlev HEBM',level='No same-chemistry consolidated untreated control',records=2,chemistries=2,independent_synthesis_replicates=None)]
    pd.DataFrame(scopes).to_csv(HERE/'comparison_scope_audit.csv',index=False)
    original_path=OLD/'00_data_audit/original_observations.csv'
    if not (INPUT/'original_observations.csv').exists():shutil.copyfile(original_path,INPUT/'original_observations.csv')
    original=pd.read_csv(INPUT/'original_observations.csv').iloc[:9]
    scales=[]
    for series in ['Guo2023','Qin2022']:
        g=frame[frame.series.eq(series)]
        for metric in ['r_min','N_eff_over_n']:
            within=g[metric].max()-g[metric].min()
            between=original[metric].max()-original[metric].min()
            scales.append(dict(series=series,endpoint=metric,within_chemistry_range=within,
               original_nine_between_chemistry_range=between,range_ratio=within/between,
               reference_records=9,reference_chemistries=9,
               caveat='Descriptive scale comparison only; Qin2022 specimen EDS is not matrix endpoint; no variance decomposition. Original published rounding/near-background conventions retained.'))
    pd.DataFrame(scales).to_csv(HERE/'within_vs_between_chemistry_scale.csv',index=False)
    manifest=dict(inputs=[dict(path=str((INPUT/name).relative_to(NEW)),sha256=hashlib.sha256((INPUT/name).read_bytes()).hexdigest()) for name in list(sources)+['original_observations.csv']],
       condition_rows=len(frame),factorial_contrasts=len(contrasts),within_source_pair_metric_rows=len(pairrows),
       frozen_scores_constant_within_each_series=True,censored_phase_values_zero_imputed=False,
       numerical_checks={'ratios_mean_one':bool(all(abs(np.mean([v for k,v in endpoints(json.loads(r.vector_json)).items() if k.startswith('ratio_')])-1)<1e-12 for _,r in frame.iterrows())),
       'retention_in_0_1':bool(frame.r_min.between(0,1).all()),'evenness_in_0_1':bool(frame.N_eff_over_n.between(0,1).all())})
    (HERE/'verification.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(frame[['record_id','r_min','N_eff_over_n','limiting_cation','second_lowest_ratio','mean_two_lowest_ratio']].to_string(index=False))
    print(pd.DataFrame(contrasts).query("metric in ['r_min','N_eff_over_n','ratio_Cr','O_EDS_at_percent']").to_string(index=False))

if __name__=='__main__':main()
