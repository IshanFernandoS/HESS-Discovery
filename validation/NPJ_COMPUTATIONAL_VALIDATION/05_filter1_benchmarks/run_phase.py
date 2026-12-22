"""Phase benchmarks with chemistry-embargoed source folds and exact frozen support."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,hashlib,time,copy,re
import numpy as np,pandas as pd,joblib
from scipy.stats import rankdata,spearmanr,kendalltau
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,confusion_matrix
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent;PROJECT=ROOT.parent
DATA=ROOT/'reproducibility/source_data/Supplementary_Data_1'
OUT=ROOT/'03_overlap_free_validation'
INPUT=HERE/'inputs';INPUT.mkdir(exist_ok=True)
def read(p):return pd.read_csv(p,float_precision='round_trip')
def write(f,rows):pd.DataFrame(rows).to_csv(f,index=False)
def operator(x,R,train=None):
    terms=[]
    if train is None:
        for a in x.T:
            b=pd.qcut(a,20,duplicates='drop',labels=False)
            levels=np.unique(b)
            avg=pd.DataFrame([R[b==v].mean(0) for v in levels]).rolling(3,center=True,min_periods=1).mean().to_numpy()
            terms.append(avg[np.searchsorted(levels,b)])
    else:
        for a in x.T:
            bins,edges=pd.qcut(a[train],min(20,len(train)),duplicates='drop',retbins=True,labels=False)
            levels=np.unique(bins)
            avg=pd.DataFrame([R[train][bins==v].mean(0) for v in levels]).rolling(3,center=True,min_periods=1).mean().to_numpy()
            b=np.searchsorted(edges[1:-1],a,side='left')
            # qcut can skip integer bin labels when training values contain ties.
            np.testing.assert_array_equal(b[train],bins)
            occupied_position=np.clip(np.searchsorted(levels,b),0,len(levels)-1)
            terms.append(avg[occupied_position])
    return np.stack(terms),np.mean(terms,axis=0)
def support(R,E,ix,y):
    vec=(R[ix][y==1].sum(0)+1)/(R[ix].sum(0)+2)
    return E@vec,R@vec

def qorder(scores,orders):
    q=np.empty(len(scores))
    for n in np.unique(orders):
        m=orders==n;q[m]=(rankdata(-np.round(scores[m],8),method='average')-.5)/m.sum()
    return q

def metric(y,score,selected,w):
    pred=np.asarray(selected,bool);y=np.asarray(y,int)
    both=np.unique(y).size==2
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1],sample_weight=w).ravel()
    return dict(n=len(y),chemistry_weight_sum=float(w.sum()),single=int(y.sum()),multi=int((1-y).sum()),AUROC=roc_auc_score(y,score,sample_weight=w) if both else np.nan,PR_AUC=average_precision_score(y,score,sample_weight=w) if y.sum() else np.nan,balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if both else np.nan,sensitivity=tp/(tp+fn) if tp+fn else np.nan,specificity=tn/(tn+fp) if tn+fp else np.nan,precision=tp/(tp+fp) if tp+fp else 0.,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,MCC=matthews_corrcoef(y,pred,sample_weight=w) if both else np.nan,single_retained=tp/(tp+fn) if tp+fn else np.nan,multi_rejected=tn/(tn+fp) if tn+fp else np.nan,enrichment=(tp/(tp+fp))/(np.sum(w*y)/w.sum()) if tp+fp and np.sum(w*y) else np.nan)

def main():
    global DATA
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data1',type=Path,default=(INPUT/'data1' if (INPUT/'data1').exists() else DATA));args=parser.parse_args();DATA=args.data1
    t=time.monotonic();data=read(DATA/'analyses/descriptor_support/inputs/descriptor_inputs.csv')
    schema=json.loads((DATA/'analyses/descriptor_support/inputs/descriptor_schema.json').read_text())
    features=[x['feature_key'] for x in schema];raw=[x['raw_column'] for x in schema]
    x=data[features].to_numpy();X=data[raw].to_numpy();order=data.n_metals.to_numpy()
    R=np.load(DATA/'analyses/descriptor_support/inputs/gmm_responsibilities.npz',allow_pickle=False)['responsibilities']
    terms,E=operator(x,R); ids=pd.Index(data.Composition)
    ix=np.flatnonzero(data.Exp_Phase.notna());y=data.Exp_Phase.iloc[ix].to_numpy()
    B,direct=support(R,E,ix,y);pool=read(DATA/'screening/frozen_scores_3301.csv').set_index('Composition').loc[ids]
    np.testing.assert_array_equal(np.round(B,8),pool.B_raw.to_numpy())
    compilation=read(INPUT/'expanded_literature.csv' if (INPUT/'expanded_literature.csv').exists() else PROJECT/'validation_added_value_audit_20261014/inputs/phase/expanded_literature.csv')
    comp=compilation[compilation.study.eq('Manuscript Table S6')].copy()
    assert len(comp)==len(ix)==45 and comp.Composition.nunique()==45
    comp=comp.set_index('Composition').loc[ids[ix]].reset_index()
    np.testing.assert_array_equal(comp.phase_label,y)
    comp['sources']=comp.doi.str.split(';').apply(lambda a:[x.strip() for x in a])
    comp['weight']=1.;comp.to_csv(INPUT/'phase_compilation_45.csv',index=False)
    records=[]
    for rr in comp.itertuples():
        for source in rr.sources:records.append(dict(record_id=rr.record_id,Composition=rr.Composition,doi=source,phase_target=rr.phase_label,source_locator=rr.source_locator,processing=rr.processing,evidence_level=rr.evidence_level))
    c45=pd.DataFrame(records)
    membership=read(INPUT/'fold_membership.csv' if (INPUT/'fold_membership.csv').exists() else PROJECT/'validation_added_value_audit_20261014/inputs/phase/fold_membership.csv')
    c36=membership[membership.role.eq('test')].drop_duplicates('record_id').copy()
    assert len(c36)==36 and c36.Composition.nunique()==34 and c36.doi.nunique()==6
    c36.to_csv(INPUT/'archived_characterization_36.csv',index=False)
    geometry=joblib.load(DATA/'release_artifacts/basin_geometry.joblib')
    ablations={}
    for j,feat in enumerate(features):
        keep=np.arange(8)!=j
        scaled=StandardScaler().fit_transform(x[:,keep])
        mix=GaussianMixture(n_components=28,covariance_type='full',tol=1e-4,reg_covar=1e-6,max_iter=500,n_init=1,random_state=42).fit(scaled)
        ra=mix.predict_proba(scaled);_,ea=operator(x[:,keep],ra)
        ablations[feat]=(ra,ea)
        print('ablation geometry',feat,mix.converged_,flush=True)
    classic=read(DATA/'screening/classical_chemistry_features.csv').set_index('Composition').loc[ids]
    print('classic',classic.columns.tolist(),flush=True)
    risk=pool.negative_radius_mismatch.to_numpy()
    folds=[];oof=[]
    for cohort,records in [('compiled_calibration',c45),('characterization',c36)]:
        for source in sorted(records.doi.unique()):
            test=records[records.doi.eq(source)]
            embargo=set(test.Composition)
            train=records[~records.doi.eq(source)&~records.Composition.isin(embargo)].copy()
            collapsed=train.groupby('Composition').phase_target.agg(['min','max','mean'])
            collapsed=collapsed[collapsed['min'].eq(collapsed['max'])]
            ti=ids.get_indexer(collapsed.index);ty=collapsed['mean'].to_numpy();testix=ids.get_indexer(test.Composition)
            assert (ti>=0).all() and (testix>=0).all()
            folds.append(dict(cohort=cohort,source=source,test_reports=len(test),test_chemistries=len(embargo),train_chemistries=len(ti),train_single=int(ty.sum()),train_multi=int((1-ty).sum()),embargoed_duplicate_train_records=int((~records.doi.eq(source)&records.Composition.isin(embargo)).sum())))
            base,direct=support(R,E,ti,ty)
            preds={'basin_frozen_geometry':base,'direct_GMM':direct,'descriptor_mean':x.mean(1),'radius_mismatch':risk,'EFA':pool.EFA_raw.to_numpy(),'majority':np.full(len(x),ty.mean()),'random':np.random.default_rng(42).random(len(x)),'formation_energy_mean':pool.negative_average_enthalpy.to_numpy()}
            for j,feature in enumerate(features):preds['single_'+feature]=x[:,j]
            for feature,(ra,ea) in ablations.items():preds['without_'+feature]=support(ra,ea,ti,ty)[0]
            for mode in ['pool_preprocessing','train_preprocessing']:
                transformer=StandardScaler().fit(X if mode=='pool_preprocessing' else X[ti])
                z=transformer.transform(X)
                estimators={'logistic':LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,random_state=42),'random_forest':RandomForestClassifier(n_estimators=200,max_depth=4,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1),'extra_trees':ExtraTreesClassifier(n_estimators=200,max_depth=4,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1),'SVC':SVC(C=1.,gamma='scale',class_weight='balanced'),'kNN':KNeighborsClassifier(n_neighbors=min(5,len(ti)),weights='distance'),'naive_bayes':GaussianNB()}
                if len(np.unique(ty))==2:
                    for name,model in estimators.items():
                        model.fit(z[ti],ty)
                        preds[name+'_'+mode]=model.predict_proba(z)[:,list(model.classes_).index(1)] if hasattr(model,'predict_proba') else model.decision_function(z)
                    for name,cols in [('radius_only',[0]),('formation_only',[0,1,3,6])]:
                        zz=risk[:,None] if name=='radius_only' else z[:,cols]
                        model=LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,random_state=42).fit(zz[ti],ty)
                        preds[name+'_'+mode]=model.predict_proba(zz)[:,1]
                if mode=='train_preprocessing':
                    gmm=GaussianMixture(n_components=min(5,max(1,len(ti)//4)),covariance_type='full',reg_covar=1e-4,max_iter=500,n_init=3,random_state=42).fit(z[ti]);rt=gmm.predict_proba(z)
                    _,et=operator(z,rt,ti);preds['basin_train_geometry_k5']=support(rt,et,ti,ty)[0]
            for name,score in preds.items():
                if np.any(~np.isfinite(score)):raise ValueError((cohort,source,name))
                q=qorder(score,order)
                for rr,ii in zip(test.itertuples(),testix):oof.append(dict(cohort=cohort,source=source,record_id=rr.record_id,Composition=rr.Composition,phase_target=rr.phase_target,method=name,score=float(score[ii]),q=float(q[ii])))
            print('fold',cohort,source,len(ti),len(test),flush=True)
    pred=pd.DataFrame(oof)
    # Each chemistry contributes one total unit, including contradictory routes.
    weights=pred[['cohort','source','record_id','Composition']].drop_duplicates().groupby(['cohort','Composition']).size()
    pred['weight']=[1/weights[c,k] for c,k in zip(pred.cohort,pred.Composition)]
    pred.to_csv(HERE/'out_of_fold_predictions.csv',index=False);write(HERE/'fold_audit.csv',folds)
    metrics=[];per=[];curves=[]
    for (cohort,method),g in pred.groupby(['cohort','method']):
        d=metric(g.phase_target,g.score,g.q<=.30,g.weight)
        metrics.append(dict(cohort=cohort,method=method,**d))
        for source,u in g.groupby('source'):per.append(dict(cohort=cohort,method=method,source=source,**metric(u.phase_target,u.score,u.q<=.30,u.weight)))
        for alpha in np.arange(.05,.501,.05):curves.append(dict(cohort=cohort,method=method,alpha=round(float(alpha),3),**metric(g.phase_target,g.score,g.q<=alpha,g.weight)))
    write(HERE/'comparative_performance.csv',metrics);write(HERE/'per_source_performance.csv',per);write(HERE/'retained_fraction_curves.csv',curves)
    # Exact original and chemistry/source exclusions, with the pool geometry held fixed.
    retention=read(DATA/'screening/retention_records.csv');lit=set(retention.loc[~retention.this_work,'Composition'])
    source_dois=set(sum(comp.loc[comp.Composition.isin(lit),'sources'].tolist(),[]))
    masks={'A_original':np.ones(len(ix),bool),'B_chemistry_excluded':~comp.Composition.isin(lit).to_numpy(),'C_source_excluded':~comp.sources.apply(lambda ss:bool(set(ss)&source_dois)).to_numpy()}
    supports=pd.DataFrame({'Composition':ids});scenario=[]
    for name,mask in masks.items():
        s,d=support(R,E,ix[mask],y[mask]);supports[name]=np.round(s,8)
        scenario.append(dict(scenario=name,removed=len(ix)-int(mask.sum()),remaining=int(mask.sum()),single=int(y[mask].sum()),multi=int((1-y[mask]).sum()),affected_source_dois=';'.join(sorted(source_dois)) if name=='C_source_excluded' else '',max_abs_B_change=float(np.max(abs(np.round(s,8)-pool.B_raw)))))
    for c in sorted(lit):
        mask=~comp.Composition.eq(c).to_numpy();s,_=support(R,E,ix[mask],y[mask]);supports['F_exclude_'+c]=np.round(s,8)
    supports.to_csv(OUT/'phase_support_scenarios.csv',index=False);write(OUT/'phase_scenario_audit.csv',scenario)
    source_info=[]
    training=read(DATA/'release_artifacts/hec5_split.csv');hec6=read(DATA/'release_artifacts/hec6_validation_targets.csv')
    for row in retention.itertuples():
        z=comp[comp.Composition.eq(row.Composition)]
        source_info.append(dict(sample=row.sample,Composition=row.Composition,doi=row.doi,dependency_group=row.dependency_group,phase_overlap=not z.empty,calibration_sources=';'.join(sum(z.sources.tolist(),[])),GNN_training=bool(((training.Composition==row.Composition)&training.split.eq('HEC5 training')).any()),GNN_selection=bool(((training.Composition==row.Composition)&training.split.ne('HEC5 training')).any()),HEC6_reference=row.Composition in set(hec6.Composition),repeated_retention_chemistry=int(retention.Composition.eq(row.Composition).sum()),source_scope='Table S6 DOI annotations, archival compilation; no run-resolved phase calibration provenance'))
    write(OUT/'chemistry_source_overlap.csv',source_info)
    # Correlations use exact same supplied endpoint classes and complete vector records.
    cor=[];values=[]
    for name in masks:
        cp=read(DATA/'screening/candidate_pool_scores.csv');cp['Basin_score']=supports.set_index('Composition').loc[cp.Composition,name].to_numpy()
        # local reconstruction without the stored-score assertions
        cuts=np.linspace(.05,.50,40);total=np.zeros(len(cp))
        for n,g in cp.groupby('n_metals'):
            q=qorder(g.Basin_score.to_numpy(),np.full(len(g),n));efa=g.Predicted_EFA.to_numpy()
            for alpha in cuts:
                keep=np.flatnonzero(q<=alpha)
                if len(keep):total[g.index[keep]]+=(qorder(efa[keep],np.full(len(keep),n))[:,None]<=cuts[None,:]).sum(1)
        idx=(total/1600-.075625)/(1-.075625);values.append(pd.DataFrame(dict(Composition=cp.Composition,scenario=name,B=cp.Basin_score,joint_index=idx)))
        scores=pd.Series(idx,index=cp.Composition)
        for cohort,mask in [('complete_vector',retention.endpoint_classification.eq('complete_vector_minimum')),('pooled_reports',np.ones(len(retention),bool)),('literature',~retention.this_work),('new',retention.this_work)]:
            r=retention[mask];v=scores.loc[r.Composition].to_numpy()
            cor.append(dict(scenario=name,cohort=cohort,n=len(r),unique_chemistries=r.Composition.nunique(),spearman=spearmanr(r.r_min,v).statistic,kendall_tau_b=kendalltau(r.r_min,v).statistic))
    pd.concat(values).to_csv(OUT/'phase_exclusion_candidate_scores.csv',index=False);write(OUT/'phase_exclusion_retention_associations.csv',cor)
    manifest={'elapsed_seconds':time.monotonic()-t,'n_calibration':len(ix),'class_counts':{'single':int(y.sum()),'multi':int((1-y).sum())},'calibration_compilation_sources':c45.doi.nunique(),'calibration_source_links':len(c45),'characterization_reports':len(c36),'characterization_chemistries':c36.Composition.nunique(),'characterization_sources':c36.doi.nunique(),'source_provenance_limitation':'45 row source annotations recovered from archived manuscript Table S6 compilation; primary specimen-level provenance unavailable. 36 record cohort is archived primary-characterization extraction with one cross-route label conflict.','ablation':'Each omitted descriptor refits 28-component unsupervised GMM on full candidate pool with n_init=1 fixed seed; supervised support refitted per fold. Training-geometry sensitivity uses k=min(5,n_train//4), trained on source-allowed labels only. Empty quantile bins map to the next occupied bin, clipped at the boundaries, with training assignments verified against qcut.','evaluation':'chemistry total weight=1, original within-order midrank alpha <=0.30, score rounded8 for rank. AUROC and PR AUC weighted. One-class folds AUROC and balanced accuracy undefined.'}
    (HERE/'run_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
