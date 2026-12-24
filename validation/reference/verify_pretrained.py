"""Recompute all 3,301 GNN EFA predictions and Filter-1 support scores from the released models.

Loads the selected GNN checkpoint and the fitted Filter-1 scaler and Gaussian
mixture in release_artifacts/, then checks:
  - GNN predictions for every candidate, the HEC5 hold-out set and the 22 HEC6
    reference compositions agree with the stored values to within 5e-4;
  - Filter-1 support B recomputed from the mixture responsibilities and the
    45 phase labels matches the stored scores to 1e-8.

Requires PyTorch, torch-geometric and pymatgen (see requirements.txt).
Usage: python verify_models.py
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv,GraphNorm,GlobalAttention
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
from pymatgen.core import Composition
from sklearn.metrics import mean_absolute_error,r2_score

ROOT=Path(__file__).resolve().parent
ART=ROOT/'release_artifacts'


class DeployedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs=nn.ModuleList([GATv2Conv(34,4,heads=32,dropout=.2,edge_dim=1,concat=False),
                                  GATv2Conv(4,4,heads=32,dropout=.2,concat=False)])
        self.norms=nn.ModuleList([GraphNorm(4)])
        self.dropout=nn.Dropout(.2);self.activation=nn.ReLU()
        self.gate_nn=nn.Sequential(nn.Linear(4,1),nn.Sigmoid())
        self.att_pool=GlobalAttention(gate_nn=self.gate_nn)
        self.readout_mlp=nn.Sequential(nn.Linear(4,1))

    def forward(self,data):
        out=data.x[:,:-1].float()
        for i in range(len(self.norms)):
            residual=out
            out=self.convs[i](out,data.edge_index,data.edge_attr)
            out=self.norms[i](out,batch=data.batch)
            out=self.dropout(self.activation(out))
            if out.shape==residual.shape:out=out+residual
        return self.readout_mlp(self.att_pool(out,batch=data.batch))


def graph(comp,lookup):
    symbols=[e.symbol for e in Composition(comp).elements]
    assert symbols[-1]=='C'
    x=torch.tensor(np.stack([lookup[e] for e in symbols]),dtype=torch.float32)
    index=dense_to_sparse(torch.ones((len(x),len(x)))-torch.eye(len(x)))[0]
    src,dst=index;carbon=len(x)-1
    attr=torch.zeros(src.size(0),1,dtype=x.dtype)
    mask=src==carbon;attr[mask]=x[dst[mask],-1].unsqueeze(-1)
    mask2=(dst==carbon)&~mask;attr[mask2]=x[src[mask2],-1].unsqueeze(-1)
    mm=~(mask|mask2);attr[mm]=torch.abs(x[src[mm],-1]-x[dst[mm],-1]).unsqueeze(-1)
    return Data(x=x,edge_index=index,edge_attr=attr,batch=torch.zeros(len(x),dtype=torch.long))


def main():
    torch.set_num_threads(1)
    pool=pd.read_csv(ROOT/'screening/candidate_pool_scores.csv')
    saved=json.loads((ART/'run_summary.json').read_text())
    checksum=hashlib.sha256((ART/'finetuned_checkpoint.pth').read_bytes()).hexdigest()
    assert checksum==saved['selected_sha256']
    model=DeployedEncoder();model.load_state_dict(torch.load(ART/'finetuned_checkpoint.pth',map_location='cpu',weights_only=True));model.eval()
    features=pd.read_csv(ART/'element_features.csv',index_col='element')
    assert features.shape[1] == 35
    split = pd.read_csv(ART / "hec5_split.csv")
    assert split.Composition.is_unique
    assert split.split.value_counts().to_dict() == {"HEC5 training": 490, "HEC5 holdout guard": 55}
    lookup={e:row.to_numpy(dtype=np.float32) for e,row in features.iterrows()}
    with torch.no_grad():
        pred=np.array([float(model(graph(comp,lookup)).item()) for comp in pool.Composition])
    # Float32 inference is checked to 5e-4 EFA units; the stored scores are used for all ranking.
    np.testing.assert_allclose(pred,pool.Predicted_EFA,rtol=0,atol=5e-4)
    metrics={}
    for name in ['holdout','hec6']:
        data=pd.read_csv(ART/f'{name}_predictions.csv')
        assert len(data) == {"holdout": 55, "hec6": 22}[name]
        with torch.no_grad():values=np.array([model(graph(c,lookup)).item() for c in data.Composition])
        np.testing.assert_allclose(values,data.Finetuned_EFA,rtol=0,atol=5e-4)
        actual=data['Actual_EFA'] if 'Actual_EFA' in data else data['EFA']
        metrics[name]=dict(n=len(data),mae=mean_absolute_error(actual,values),r2=r2_score(actual,values))
    geometry=joblib.load(ART/'basin_geometry.joblib');d=pd.read_csv(ART/'basin_inputs.csv')
    assert geometry["gmm"].n_components == 28 and geometry["gmm"].covariance_type == "full"
    assert d.Exp_Phase.value_counts().to_dict() == {1: 35, 0: 10}
    active=geometry['features'];assert len(active)==8 and 'norm_rmis' not in active
    x=geometry['scaler'].transform(d[active].to_numpy())
    r=geometry['gmm'].predict_proba(x);y=d.Exp_Phase.to_numpy()
    support=(r[y==1].sum(axis=0)+1)/(r[np.isfinite(y)].sum(axis=0)+2)
    p=r@support;terms=[]
    for col in active:
        bins=pd.qcut(d[col],q=20,duplicates='drop',labels=False).to_numpy(int)
        occupied=np.unique(bins)
        means=np.array([p[bins==i].mean() for i in occupied])
        smoothed=pd.Series(means).rolling(3,center=True,min_periods=1).mean().to_numpy()
        terms.append(smoothed[np.searchsorted(occupied,bins)])
    score=np.mean(terms,axis=0).round(8)
    comparison=d[['Composition']].assign(recomputed_basin=score).merge(pool[['Composition','Basin_score']],on='Composition',validate='one_to_one')
    np.testing.assert_allclose(comparison.recomputed_basin,comparison.Basin_score,atol=1e-8,rtol=0)
    result=dict(checkpoint_sha256=checksum,all_3301_efa_predictions_verified=True,efa_absolute_tolerance=5e-4,
                maximum_efa_difference=float(np.max(abs(pred-pool.Predicted_EFA))),
                mean_absolute_efa_difference=float(np.mean(abs(pred-pool.Predicted_EFA))),
                number_not_bitwise_identical=int(np.sum(pred!=pool.Predicted_EFA.to_numpy())),
                predictions_exceeding_tolerance=int(np.sum(abs(pred-pool.Predicted_EFA)>5e-4)),
                all_3301_filter1_scores_verified=True,active_inputs=active,reference_set_metrics=metrics)
    from scipy.stats import spearmanr
    import sys
    sys.path.insert(0,str(ROOT/'screening'))
    from joint_selection import reconstruct, qr, CUTS, F0
    original=reconstruct(pool.copy())
    inferred=pool.copy();inferred['Predicted_EFA']=pred
    # Diagnostic recomputation: inferred scores are not expected to satisfy
    # assertions against the frozen EFA rank column. Preserve that verifier.
    new_indices=np.zeros(len(inferred));new_priorities=np.zeros(len(inferred))
    for order,g in inferred.groupby('n_metals'):
        qb=qr(g.Basin_score);vals=np.round(g.Predicted_EFA.to_numpy(),8)
        new_priorities[g.index]=1-qr(vals)
        frequency=np.zeros(len(g))
        for cut in CUTS:
            keep=qb<=cut
            if keep.any():frequency[keep]+=(qr(vals[keep])[:,None]<=CUTS[None,:]).sum(axis=1)/1600
        new_indices[g.index]=(frequency-F0)/(1-F0)
    inferred['sequential_reconstructed']=new_indices
    result['changed_within_order_efa_priorities']=int(np.sum(abs(new_priorities-pool.efa_priority)>1e-12))
    result['prediction_spearman']=float(spearmanr(pred,pool.Predicted_EFA).statistic)
    result['indices_changed_above_1e_minus_12']=int(np.sum(abs(original.sequential_reconstructed-inferred.sequential_reconstructed)>1e-12))
    output=ROOT.parent/'results/release_verification';output.mkdir(parents=True,exist_ok=True)
    (output/'inference_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    pd.DataFrame({'Composition':pool.Composition,'stored_EFA':pool.Predicted_EFA,'recomputed_EFA':pred,'absolute_difference':abs(pred-pool.Predicted_EFA),'recomputed_within_order_priority':new_priorities,'stored_within_order_priority':pool.efa_priority,'recomputed_joint_index':inferred.sequential_reconstructed,'frozen_joint_index':pool.joint_index}).to_csv(output/'candidate_inference_comparison.csv',index=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
