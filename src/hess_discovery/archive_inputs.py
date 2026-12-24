"""Recover compatibility inputs deterministically from the three data archives.

Only the resource working tree is written. Installed inputs remain immutable.
No model fitting, new sampling or inference occurs here.
"""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[2]


def copy(source, target):
    source, target = Path(source), Path(target)
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)


def prepare_inputs(work):
    from .data import digest
    for row in json.loads((SOURCE/'configs/benchmark_resources.json').read_text()):
        source=SOURCE/row['path']
        if digest(source)!=row['sha256']:
            raise ValueError('Benchmark reference checksum mismatch: '+row['path'])
        copy(source,work/row['work_path'])
        if digest(work/row['work_path'])!=row['sha256']:
            raise ValueError('Working benchmark reference differs: '+row['work_path'])
    mapping = json.loads((SOURCE/'configs/archive_resource_map.json').read_text())
    for target, source in mapping.items():
        copy(work/source, work/target)
    for folder in ['12_tables','14_reproducibility']:
        (work/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION'/folder).mkdir(parents=True,exist_ok=True)
    (work/'validation/NPJ_COMPUTATIONAL_VALIDATION/figures').mkdir(parents=True,exist_ok=True)
    inventory=json.loads((SOURCE/'configs/validation_inputs.json').read_text())
    for row in inventory:
        if '/source_data/Supplementary_Data_' in row['path']:
            source='Supplementary_Data_'+row['path'].split('/source_data/Supplementary_Data_',1)[1]
            if (work/source).is_file():
                copy(work/source,work/row['path'])
    first = work/'Supplementary_Data_1'
    records=pd.read_csv(first/'screening/retention_records.csv',float_precision='round_trip')
    destination=first/'data/figure3/Figure3B_plotted_frozen_scores.csv'
    records[['sample','joint_index']].rename(columns={'sample':'record_id','joint_index':'sequential_index'}).to_csv(destination,index=False,float_format='%.17g')
    third=work/'Supplementary_Data_3'
    scans=pd.read_csv(third/'data/sample_source_mapping.csv')
    factors=[]
    for row in scans.itertuples(index=False):
        x,y=np.loadtxt(third/'raw_xrd'/row.raw_XRD_file).T
        normalizer=float(y[(x>=34)&(x<=36)].max())
        assert normalizer>0
        factors.append(dict(sample=row.sample,source_file=row.raw_XRD_file,normalizer_raw_counts=normalizer,normalization_window_min_2theta=34,normalization_window_max_2theta=36,full_scan_max_normalized=float(y.max()/normalizer)))
    (third/'publication_figures').mkdir(exist_ok=True)
    pd.DataFrame(factors).to_csv(third/'publication_figures/xrd_display_normalization.csv',index=False,float_format='%.17g')
    transfer=work/'validation/NPJ_COMPUTATIONAL_VALIDATION/04_hec5_only_gnn/HEC_next_runs/inputs'
    for target,source in {
        'hec6_validation_targets.csv':'release_artifacts/hec6_validation_targets.csv',
        'frozen_scores_3301.csv':'screening/frozen_scores_3301.csv',
        'hec6_nested_grouped_cv.csv':'analyses/hec6_checkpoint_selection/hec6_nested_grouped_cv.csv',
    }.items():
        copy(first/source,transfer/target)
    fv = work/'Supplementary_Data_2/foundation_efa_validation'
    processing=work/'validation/NPJ_PROCESSING_SENSITIVITY/04_within_chemistry_contrasts/source_inputs'
    copy(SOURCE/'configs/processing_matrix_records.json',processing/'group_A_records.json')
    copy(SOURCE/'configs/processing_specimen_records.json',processing/'group_B_records.json')
    copy(first/'analyses/screening_comparisons/baseline_method_scores.csv',processing/'frozen_scores.csv')
    phase=work/'validation/NPJ_COMPUTATIONAL_VALIDATION/05_filter1_benchmarks'
    for name in ['out_of_fold_predictions.csv','comparative_performance.csv']:
        copy(first/'analyses/phase_support'/name,phase/name)
    for name in ['expanded_literature.csv','fold_membership.csv','archived_characterization_36.csv']:
        copy(first/'analyses/phase_support'/name,phase/'inputs'/name)
    copy(first/'analyses/calibration_exclusion/calibration_counts.csv',work/'validation/NPJ_COMPUTATIONAL_VALIDATION/03_overlap_free_validation/phase_scenario_audit.csv')
    if not (phase/'per_source_performance.csv').exists():
        import importlib.util
        path=phase/'run_phase.py'
        spec=importlib.util.spec_from_file_location('phase_metrics',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        frame=pd.read_csv(phase/'out_of_fold_predictions.csv',float_precision='round_trip')
        rows=[]
        for keys,g in frame.groupby(['cohort','method','source']):
            row=dict(zip(['cohort','method','source'],keys))
            row.update(module.metric(g.phase_target,g.score,g.q<=.30,g.weight));rows.append(row)
        pd.DataFrame(rows).to_csv(phase/'per_source_performance.csv',index=False,float_format='%.17g')
    for name in ['hec6_nested_leave_one_out_predictions.csv','hec6_nested_performance_summary.csv']:
        copy(first/'analyses/hec6_checkpoint_selection'/name,work/'Supplementary_Data_2/hec6_gnn_reference'/name)
    # Energy records already carry the exact structure paths and configuration IDs.
    for energy, manifest in [
        ('representative_ensembles/data/configuration_energies.csv',
         'representative_ensembles/data/structure_manifest.csv'),
        ('representative_ensembles/hec6_representative_benchmark/data/hec6_representative_configuration_energies.csv',
         'representative_ensembles/hec6_representative_benchmark/data/hec6_representative_structure_manifest.csv'),
        ('data/mace_hec6_new_pocc.csv', 'data/hec6_new_pocc_configuration_manifest.csv')]:
        p=fv/manifest
        if not p.exists():
            frame=pd.read_csv(fv/energy,float_precision='round_trip')
            frame=frame.drop_duplicates('structure_path')
            assert frame.structure_path.notna().all()
            p.parent.mkdir(parents=True,exist_ok=True)
            frame.to_csv(p,index=False,float_format='%.17g')
    # Unpack stored arrays into the historical seed-file interface without sampling.
    with np.load(first/'analyses/gnn_dropout/dropout_ensembles.npz',allow_pickle=False) as z:
        for seed in [42,123,2024,2025,2026]:
            p=first/f'analyses/gnn_dropout/full_pool_draws_seed_{seed}.npz'
            if not p.exists():
                np.savez_compressed(p,scores=z[f'scores_seed_{seed}'],compositions=z['compositions'],orders=z['orders'])
    draws=work/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION/08_uncertainty_and_robustness/source_inputs'
    copy(first/'analyses/gnn_dropout/draw_columns.csv',draws/'draw_columns.csv')
    # Recover the stored full-universe arrays, preserving their original dtype.
    if not all((draws/f'draws_seed_{seed}.npy').exists() for seed in [11,23,42,71,101]):
        with np.load(first/'analyses/gnn_dropout/full_universe_dropout.npz',allow_pickle=False) as z:
            for seed in [11,23,42,71,101]:
                np.save(draws/f'draws_seed_{seed}.npy',z[f'efa_seed_{seed}'],allow_pickle=False)
    observation=work/'validation/NPJ_PAIRED_LOCO_VALIDATION/01_input_inventory'
    observation.mkdir(parents=True,exist_ok=True)
    copy(first/'analyses/screening_comparisons/measured_priorities.npz',observation/'frozen_measured_priorities.npz')
    frame=pd.read_csv(first/'analyses/screening_comparisons/complete_vector_records.csv',float_precision='round_trip')
    assert len(frame)==9 and frame.record_id.is_unique
    frame.to_csv(observation/'original_nine_records.csv',index=False,float_format='%.17g')
    frame.to_csv(observation/'original_vector_provenance.csv',index=False,float_format='%.17g')
    frame.to_csv(processing/'original_observations.csv',index=False,float_format='%.17g')
    copy(first/'screening/frozen_scores_3301.csv',observation/'frozen_candidate_universe.csv')
    import hashlib
    sources=[first/'screening/retention_records.csv',first/'analyses/screening_comparisons/measured_priorities.npz',first/'analyses/screening_comparisons/complete_vector_records.csv']
    pd.DataFrame([dict(key=p.name,project_relative_path='../'+p.relative_to(work).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources]).to_csv(observation/'source_inventory.csv',index=False)
    cohorts={'A_nine':frame.record_id.tolist(),
             'B_Yfree_six':frame.loc[frame.Y_present.eq(0),'record_id'].tolist(),
             'C_new_six':frame.loc[frame.this_work.astype(bool),'record_id'].tolist(),
             'Wang_source_three':frame.loc[frame.record_id.str.contains('Wang20'),'record_id'].tolist()}
    assert [len(cohorts[k]) for k in ['A_nine','B_Yfree_six','C_new_six']]==[9,6,6]
    assert len(cohorts['Wang_source_three'])==3
    (observation/'cohorts.json').write_text(json.dumps(cohorts,indent=2))
    with np.load(observation/'frozen_measured_priorities.npz',allow_pickle=False) as z:
        names=z['methods'].tolist()
    methods=pd.read_csv(SOURCE/'configs/observation_methods.csv')
    assert methods.method.tolist()==names
    methods.to_csv(observation/'method_definitions.csv',index=False)
    targets=pd.read_csv(SOURCE/'configs/reference_multicriteria_values.csv')
    columns={'precision3_percent':'precision3_percent','exact3_percent':'exact3_percent',
             'all9_retention':'mean_retention_A','all9_evenness':'mean_evenness_A',
             'Yfree6_retention':'mean_retention_B','Yfree6_evenness':'mean_evenness_B'}
    pd.DataFrame([dict(method=r.manuscript_method if r.manuscript_method!='EFA percentile' else 'Within-order EFA percentile',
                       field=field,reported_value=getattr(r,col),pdf_page='Table S33')
                  for r in targets.itertuples() for col,field in columns.items()]).to_csv(observation/'prior_manuscript_table_S33_targets.csv',index=False)


def measured_budget_summaries(work):
    """Reconstruct tied-shortlist summaries from deposited 5,000-pass priorities.

    This uses the existing analytic uniform-boundary engine. It does not resample
    the dropout ensemble or optimize any criterion or endpoint.
    """
    import importlib.util
    path=SOURCE/'validation/observation_sensitivity/scripts/loco_engine.py'
    spec=importlib.util.spec_from_file_location('boundary_expectations',path)
    engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    first=work/'Supplementary_Data_1'
    records=pd.read_csv(first/'analyses/screening_comparisons/complete_vector_records.csv',float_precision='round_trip').set_index('record_id')
    with np.load(first/'analyses/screening_comparisons/measured_priorities.npz',allow_pickle=False) as z:
        ids=z['record_ids'].tolist();scores=z['scores'];names=z['methods'].tolist()
    records=records.loc[ids]
    definitions=pd.read_csv(SOURCE/'configs/observation_methods.csv')
    rename=dict(zip(definitions.method,definitions.original_label))
    names=[rename.get(n,n) for n in names]
    output=work/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION'
    destination=output/'16_MCDM_benchmarks/06_uncertainty_propagation'
    destination.mkdir(parents=True,exist_ok=True)
    summaries=[];memberships=[]
    definitions={'complete_vector_9':np.ones(len(records),bool),
                 'Y_free_complete_6':records.Y_present.eq(0).to_numpy(),
                 'new_6':records.this_work.astype(bool).to_numpy()}
    for cohort,use in definitions.items():
        frame=records[use];n=len(frame)
        result,inclusion,_,_=engine.evaluate(scores[:,:,use],frame[['r_min','N_eff_over_n']].to_numpy())
        for e,endpoint in enumerate(['r_min','N_eff_over_n']):
            expected=result[:,:,:,e,2]
            np.savez_compressed(destination/f'complete_vector_expected_{cohort}_{endpoint}.npz',expected=expected,methods=np.array(names))
            old=output/'08_uncertainty_and_robustness';old.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(old/f'complete_vector_expected_{cohort}_{endpoint}.npz',expected=expected,methods=np.array(names))
            for j,method in enumerate(names):
                for k in range(1,n):
                    summaries.append(dict(source='EFA_only_equal_weights',cohort=cohort,endpoint=endpoint,method=method,k=k,n=n,expected_mean=expected[:,j,k-1].mean(),optimal_shortlist_probability=result[:,j,k-1,e,1].mean()))
                    for i,record_id in enumerate(frame.index):
                        memberships.append(dict(source='EFA_only_equal_weights',cohort=cohort,endpoint=endpoint,method=method,k=k,record_id=record_id,inclusion_frequency=inclusion[j,k-1,i]))
    pd.DataFrame(summaries).to_csv(destination/'complete_vector_budget_performance.csv',index=False,float_format='%.17g')
    pd.DataFrame(memberships).to_csv(destination/'complete_vector_selection_inclusion.csv',index=False,float_format='%.17g')
    np.savez_compressed(output/'08_uncertainty_and_robustness/complete_vector_measured_scores.npz',scores=scores,record_ids=np.array(ids),methods=np.array(names))


def independent_observation_references(work):
    """Rebuild outcome arrays with the separate exact-subset implementation.

    These are deterministic reconstructions, not copied historical outputs.
    The paired omission engine is checked against this independent algorithm.
    """
    import importlib
    import sys
    import hashlib
    parent=work/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION'
    path=parent/'08_uncertainty_and_robustness/uncertainty_budgets.py'
    sys.path.insert(0,str(parent))
    sys.path.insert(0,str(path.parent))
    module=importlib.import_module('uncertainty_budgets')
    first=work/'Supplementary_Data_1'
    frame=pd.read_csv(first/'analyses/screening_comparisons/complete_vector_records.csv',float_precision='round_trip').set_index('record_id')
    with np.load(first/'analyses/screening_comparisons/measured_priorities.npz',allow_pickle=False) as z:
        ids=z['record_ids'].tolist();scores=z['scores'];names=z['methods'].tolist()
    frame=frame.loc[ids]
    definitions=pd.read_csv(SOURCE/'configs/observation_methods.csv')
    names=definitions.set_index('method').loc[names,'original_label'].tolist()
    root=work/'validation/NPJ_PAIRED_LOCO_VALIDATION'
    destination=root/'00_audit/original_reference/16_MCDM_benchmarks/06_uncertainty_propagation'
    destination.mkdir(parents=True,exist_ok=True)
    for cohort,use in {'complete_vector_9':np.ones(len(frame),bool),
                       'Y_free_complete_6':frame.Y_present.eq(0).to_numpy(),
                       'new_6':frame.this_work.astype(bool).to_numpy()}.items():
        for endpoint in ['r_min','N_eff_over_n']:
            bits,card,values=module.subset_values(frame.loc[use,endpoint].to_numpy())
            _,expected=module.subset_mixture(scores[:,:,use],bits,card,values[:,0])
            np.savez_compressed(destination/f'expected_EFA_only_equal_weights_{cohort}_{endpoint}.npz',expected=expected,methods=np.array(names))
    sources=[first/'analyses/screening_comparisons/measured_priorities.npz',first/'analyses/screening_comparisons/complete_vector_records.csv']
    pd.DataFrame([dict(copy_relative_path='../../'+p.relative_to(work).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),scope='deposited input; subset outcome arrays reconstructed independently') for p in sources]).to_csv(root/'01_input_inventory/original_method_and_benchmark_manifest.csv',index=False)
