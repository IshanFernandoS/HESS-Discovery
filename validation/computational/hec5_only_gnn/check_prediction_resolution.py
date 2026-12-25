"""Assess numerical resolution for the near-constant HEC6 predictions using fixed checkpoints."""
from pathlib import Path
import json
import torch,numpy as np,pandas as pd
from scipy.stats import spearmanr
from train_transfer import ROOT,P,DeployedEncoder,graph
from torch_geometric.data import Batch
def main():
    torch.set_num_threads(1);t=ROOT/'task2'
    assert (t/'all_predictions_freeze_10seeds.json').exists()
    y=pd.read_csv(P/'inputs/hec6_validation_targets.csv').set_index('Composition').Actual_EFA
    ft=pd.read_csv(P/'inputs/element_features.csv',index_col='element')
    lookup={e:r.to_numpy(np.float32) for e,r in ft.iterrows()}; gs=[graph(c,lookup) for c in y.index]
    rows=[]
    for arm in 'AB':
        before=[];after=[]
        for seed in json.loads((ROOT/'task2_protocol.json').read_text())['seeds']:
            d=t/f'{arm}_{seed}'
            model=DeployedEncoder().eval()
            model.load_state_dict(torch.load(d/'gnn.pt',map_location='cpu',weights_only=True))
            with torch.no_grad():val=np.array([model(Batch.from_data_list([g])).item() for g in gs])
            prev=pd.read_csv(d/'predictions_3301.csv',float_precision='round_trip').set_index('Composition').loc[y.index,'gnn'].to_numpy()
            after.append(val);before.append(prev)
        a=np.mean(before,axis=0);b=np.mean(after,axis=0)
        for mode,pred in [('frozen_batch',a),('single_graph',b)]:
            rows.append(dict(arm=arm,mode=mode,n=len(y),predicted_min=pred.min(),predicted_max=pred.max(),predicted_range=np.ptp(pred),predicted_sd=np.std(pred,ddof=1),target_min=y.min(),target_max=y.max(),target_range=np.ptp(y),max_abs_difference_from_frozen=np.max(abs(a-pred)),spearman=spearmanr(y,pred).statistic,mae=float(np.abs(pred-y).mean())))
    df=pd.DataFrame(rows);df.to_csv(t/'prediction_resolution.csv',index=False);print(df.to_string(index=False))
if __name__=='__main__':main()
