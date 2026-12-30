"""Verify the two deposited source-held-out phase-support comparisons."""
import numpy as np
from sklearn.metrics import roc_auc_score
from run_phase import HERE, ROOT, metric, read

def main():
    predictions = read(HERE / 'out_of_fold_predictions.csv')
    expected = read(HERE / 'comparative_performance.csv')
    assert set(predictions.method) == {'basin_frozen_geometry', 'direct_GMM'}
    assert set(predictions.cohort) == {'characterization'}
    assert not predictions[['cohort', 'source', 'record_id', 'method']].duplicated().any()
    for row in expected.itertuples():
        group = predictions[(predictions.cohort == row.cohort) & (predictions.method == row.method)]
        values = metric(group.phase_target, group.score, group.q <= .30, group.weight)
        values['AUROC_priority'] = roc_auc_score(group.phase_target, 1-group.q, sample_weight=group.weight)
        for column in expected.columns.difference(['cohort', 'method']):
            np.testing.assert_allclose(values[column], getattr(row, column), rtol=0, atol=1e-10)
        assert len(group) == 36 and group.Composition.nunique() == 34
    audit = read(ROOT / '03_overlap_free_validation/phase_scenario_audit.csv')
    assert audit.removed.tolist() == [0, 5, 9]
    print('Verified both reported source-held-out comparisons, weighted metrics and OOF identities.')

if __name__ == '__main__':
    main()
