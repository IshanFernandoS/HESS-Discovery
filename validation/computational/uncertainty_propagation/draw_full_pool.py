"""Fixed-checkpoint MC dropout with cached deterministic attention inputs."""
from pathlib import Path
import argparse,time,sys,json,hashlib
import numpy as np,pandas as pd,torch
from torch_geometric.data import Batch
R=Path(__file__).resolve().parents[1]
SOURCE=R/'reproducibility/source_data/Supplementary_Data_1'
sys.path.insert(0,str(SOURCE))
from verify_models import DeployedEncoder,graph
def prepare(batch,model):
    conv=model.convs[0];model.eval()
    with torch.no_grad():
        _,(edge,alpha)=conv(batch.x[:,:-1],batch.edge_index,batch.edge_attr,return_attention_weights=True)
        source=conv.lin_l(batch.x[:,:-1]).view(-1,32,4)[edge[0]]
    return batch,edge[1],alpha,source
def draw(model,cache,training=True):
    batch,dst,alpha,source=cache;conv=model.convs[0]
    weights=torch.nn.functional.dropout(alpha,p=conv.dropout,training=training)
    messages=source*weights.unsqueeze(-1)
    full=torch.zeros((batch.x.size(0),32,4),dtype=source.dtype)
    full.index_add_(0,dst,messages)
    out=full.mean(1)+conv.bias
    out=model.norms[0](out,batch=batch.batch)
    out=torch.nn.functional.dropout(model.activation(out),p=.2,training=training)
    return model.readout_mlp(model.att_pool(out,batch=batch.batch)).view(-1)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--count',type=int,default=1000);a=ap.parse_args()
    torch.set_num_threads(1)
    out=R/'06_uncertainty_propagation';out.mkdir(exist_ok=True)
    model=DeployedEncoder();model.load_state_dict(torch.load(SOURCE/'release_artifacts/finetuned_checkpoint.pth',map_location='cpu',weights_only=True))
    feature=pd.read_csv(SOURCE/'release_artifacts/element_features.csv',index_col='element')
    lookup={e:row.to_numpy(np.float32) for e,row in feature.iterrows()}
    pool=pd.read_csv(SOURCE/'screening/candidate_pool_scores.csv')
    hold=pd.read_csv(SOURCE/'release_artifacts/holdout_predictions.csv')
    h6=pd.read_csv(SOURCE/'release_artifacts/hec6_predictions.csv')
    ids=list(pool.Composition)+list(hold.Composition)+list(h6.Composition)
    cache=prepare(Batch.from_data_list([graph(c,lookup) for c in ids]),model)
    with torch.no_grad():
        for seed in [3,11,23]:
            torch.manual_seed(seed);model.train()
            native=model(cache[0]).view(-1)
            torch.manual_seed(seed);fast=draw(model,cache)
            np.testing.assert_allclose(native.numpy(),fast.numpy(),atol=2e-4,rtol=0)
        model.eval();torch.manual_seed(a.seed)
        path=out/f'draws_seed_{a.seed}.npy'
        arr=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(a.count,len(ids)))
        start=time.perf_counter()
        for i in range(a.count):
            arr[i]=draw(model,cache).numpy()
            if (i+1)%50==0:
                arr.flush();print(a.seed,i+1,round(time.perf_counter()-start,2),flush=True)
        arr.flush()
    pd.DataFrame({'Composition':ids,'cohort':['pool']*len(pool)+['HEC5 holdout']*len(hold)+['HEC6']*len(h6)}).to_csv(out/'draw_columns.csv',index=False)
    (out/f'draws_seed_{a.seed}.json').write_text(json.dumps(dict(seed=a.seed,draws=a.count,seconds=time.perf_counter()-start,checkpoint_sha256=hashlib.sha256((SOURCE/'release_artifacts/finetuned_checkpoint.pth').read_bytes()).hexdigest(),native_agreement_atol=2e-4)))
if __name__=='__main__':main()
