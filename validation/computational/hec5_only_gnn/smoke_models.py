"""Replay selected frozen predictions through the supplied graph implementation."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import torch,joblib
from torch_geometric.data import Batch
from train_transfer import graph,DeployedEncoder,P,ROOT,baseline
def main():
    torch.set_num_threads(1)
    data=pd.read_csv(P/'inputs/element_features.csv',index_col='element')
    lookup={e:r.to_numpy(np.float32) for e,r in data.iterrows()}
    n=0
    for seed in json.loads((ROOT/'task2_protocol.json').read_text())['seeds']:
        for arm in 'AB':
            d=ROOT/'task2'/f'{arm}_{seed}'
            pred=pd.read_csv(d/'predictions_3301.csv',float_precision='round_trip')
            group=pred.groupby('n_metals',sort=True).head(1)
            model=DeployedEncoder();model.load_state_dict(torch.load(d/'gnn.pt',weights_only=True,map_location='cpu'));model.eval()
            with torch.no_grad():a=model(Batch.from_data_list([graph(c,lookup) for c in group.Composition])).view(-1).numpy()
            np.testing.assert_allclose(a,group.gnn,rtol=0,atol=5e-4)
            v=np.stack([baseline(c,lookup) for c in group.Composition])
            for key in ['ridge','forest']:
                np.testing.assert_allclose(joblib.load(d/(key+'.joblib')).predict(v),group[key],rtol=1e-12,atol=1e-11)
            n+=len(group)
    print(f'Reloaded all 30 models and reproduced all three predictions on {n} order-stratified test rows.')
if __name__=='__main__':main()
