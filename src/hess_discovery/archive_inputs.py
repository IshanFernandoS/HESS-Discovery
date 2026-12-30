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
    complete=records[records.same_scope_complete_vector_available.astype(bool)].copy()
    assert len(complete)==9
    complete.to_csv(processing/'original_observations.csv',index=False,float_format='%.17g')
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
