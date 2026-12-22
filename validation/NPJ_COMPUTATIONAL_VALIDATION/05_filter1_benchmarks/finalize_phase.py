"""Extend frozen OOF tables, preserve source inputs and verify phase outputs."""
from pathlib import Path
import json,hashlib,shutil,sys
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from run_phase import HERE,ROOT,PROJECT,DATA,metric,read
P=HERE/'inputs'
if not DATA.exists():DATA=P/'data1'
files=['analyses/descriptor_support/inputs/descriptor_inputs.csv','analyses/descriptor_support/inputs/descriptor_schema.json','analyses/descriptor_support/inputs/gmm_responsibilities.npz','screening/frozen_scores_3301.csv','screening/candidate_pool_scores.csv','screening/retention_records.csv','screening/classical_chemistry_features.csv','release_artifacts/basin_geometry.joblib','release_artifacts/hec5_split.csv','release_artifacts/hec6_validation_targets.csv']
provenance=[]
for name in files:
 dst=P/'data1'/name;dst.parent.mkdir(parents=True,exist_ok=True)
 if (DATA/name).resolve()!=dst.resolve():shutil.copy2(DATA/name,dst)
 provenance.append(dict(archive='Supplementary_Data_1',path=name,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
for name in ['expanded_literature.csv','fold_membership.csv']:
 src=PROJECT/'validation_added_value_audit_20261014/inputs/phase'/name
 if src.exists():shutil.copy2(src,P/name)
 provenance.append(dict(archive='original_project',path=str(src.relative_to(PROJECT)),sha256=hashlib.sha256((P/name).read_bytes()).hexdigest()))
(P/'provenance.json').write_text(json.dumps(provenance,indent=2))
d=read(HERE/'out_of_fold_predictions.csv')
for file,groups in [('comparative_performance.csv',['cohort','method']),('per_source_performance.csv',['cohort','method','source'])]:
 table=read(HERE/file);vals=[]
 for keys,g in d.groupby(groups):
  rec=dict(zip(groups,keys));s=1-g.q;y=g.phase_target;w=g.weight
  rec.update(AUROC_priority=roc_auc_score(y,s,sample_weight=w) if y.nunique()==2 else np.nan,PR_AUC_priority=average_precision_score(y,s,sample_weight=w) if y.sum() else np.nan)
  vals.append(rec)
 oldcols=[c for c in table if c not in ['AUROC_priority','PR_AUC_priority']]
 table[oldcols].merge(pd.DataFrame(vals),on=groups,validate='one_to_one').to_csv(HERE/file,index=False)
pool=read(P/'data1/screening/candidate_pool_scores.csv').set_index('Composition')
d['n_metals']=pool.loc[d.Composition,'n_metals'].to_numpy()
per=[]
for (cohort,method,n),g in d.groupby(['cohort','method','n_metals']):
 rec=dict(cohort=cohort,method=method,n_metals=n,**metric(g.phase_target,g.score,g.q<=.30,g.weight))
 rec['AUROC_priority']=roc_auc_score(g.phase_target,1-g.q,sample_weight=g.weight) if g.phase_target.nunique()==2 else np.nan
 per.append(rec)
pd.DataFrame(per).to_csv(HERE/'per_order_performance.csv',index=False)
conflicts=[]
cohort=read(P/'archived_characterization_36.csv')
for c,g in cohort.groupby('Composition'):
 if g.phase_target.nunique()>1:
  for rr in g.itertuples():conflicts.append(dict(Composition=c,source=rr.doi,phase_label=rr.phase_target,processing=rr.processing,material_form=rr.material_form,source_locator=rr.source_locator))
pd.DataFrame(conflicts).to_csv(HERE/'contradictory_reports.csv',index=False)
# Secondary geometry and omission benchmarks are explicit separate implementations.
audit=read(ROOT/'03_overlap_free_validation/phase_scenario_audit.csv')
assert audit.removed.tolist()==[0,5,9]
m=read(HERE/'comparative_performance.csv');base=m[(m.cohort=='characterization')&(m.method=='basin_frozen_geometry')].iloc[0]
np.testing.assert_allclose([base.sensitivity,base.specificity,base.balanced_accuracy],[.4489795918367347,.9473684210526315,.6981740064446832],rtol=0,atol=1e-10)
assert d[['cohort','source','record_id','method']].duplicated().sum()==0
print('Verified source-held-out operating point, scenario counts and all OOF record identities.')
