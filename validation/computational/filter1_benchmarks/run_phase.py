"""Phase benchmarks with chemistry-embargoed source folds and exact frozen support."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,hashlib,time,copy,re
import numpy as np,pandas as pd,joblib
from scipy.stats import rankdata,spearmanr,kendalltau
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.mixture import GaussianMixture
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
    """Recompute the retained OOF predictions with frozen GMM geometry."""
    first = ROOT/'reproducibility/source_data/Supplementary_Data_1'
    data = read(first/'analyses/descriptor_support/inputs/descriptor_inputs.csv')
    geometry = joblib.load(first/'release_artifacts/basin_geometry.joblib')
    x = data[geometry['features']].to_numpy()
    responsibilities = geometry['gmm'].predict_proba(geometry['scaler'].transform(x))
    _, evidence = operator(x, responsibilities)
    identities = pd.Index(data.Composition)
    membership = read(INPUT/'fold_membership.csv')
    records = membership[membership.role.eq('test')].drop_duplicates('record_id').copy()
    assert len(records)==36 and records.Composition.nunique()==34
    rows = []
    for source in sorted(records.doi.unique()):
        test = records[records.doi.eq(source)]
        embargo = set(test.Composition)
        train = records[~records.doi.eq(source) & ~records.Composition.isin(embargo)]
        collapsed = train.groupby('Composition').phase_target.agg(['min','max','mean'])
        collapsed = collapsed[collapsed['min'].eq(collapsed['max'])]
        ti = identities.get_indexer(collapsed.index)
        testix = identities.get_indexer(test.Composition)
        assert (ti>=0).all() and (testix>=0).all()
        base,direct = support(responsibilities,evidence,ti,collapsed['mean'].to_numpy())
        for name,score in [('basin_frozen_geometry',base),('direct_GMM',direct)]:
            q = qorder(score,data.n_metals.to_numpy())
            for record,index in zip(test.itertuples(),testix):
                rows.append(dict(cohort='characterization',source=source,record_id=record.record_id,Composition=record.Composition,phase_target=record.phase_target,method=name,score=float(score[index]),q=float(q[index])))
    actual = pd.DataFrame(rows)
    weights = actual[['cohort','source','record_id','Composition']].drop_duplicates().groupby(['cohort','Composition']).size()
    actual['weight'] = [1/weights[c,k] for c,k in zip(actual.cohort,actual.Composition)]
    keys = ['cohort','source','record_id','method']
    expected = read(HERE/'out_of_fold_predictions.csv').set_index(keys).sort_index()
    actual = actual.set_index(keys).sort_index()
    pd.testing.assert_index_equal(actual.index,expected.index)
    np.testing.assert_allclose(actual[['phase_target','score','q','weight']],expected[['phase_target','score','q','weight']],rtol=0,atol=1e-12)
    print('Recomputed all 72 reported OOF predictions from frozen geometry and source/chemistry-embargoed labels.')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
