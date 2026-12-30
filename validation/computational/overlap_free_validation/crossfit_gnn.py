"""Train HEC5-only models. No HEC6 outcome files are opened by this program."""
import argparse, hashlib, json, math, random, re, sys, time
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pandas as pd
import joblib, torch
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from torch_geometric.data import Batch
ROOT=Path(__file__).resolve().parent
P=ROOT.parent/'04_hec5_only_gnn/HEC_next_runs'
sys.path.insert(0,str(next(P.rglob('verify_models.py')).parent))
from verify_models import graph, DeployedEncoder
OUT=ROOT/'crossfit_gnn'
PROTOCOL=json.loads((ROOT.parent/'04_hec5_only_gnn/task2_protocol.json').read_text())
def metals(c):return tuple(sorted(re.findall('[A-Z][a-z]?',c.split(')')[0])))
def baseline(c,lookup):
    v=np.stack([lookup[e] for e in metals(c)]).astype(float)
    return np.r_[v.mean(0),v.std(0),len(v)]
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',required=True,type=int,choices=PROTOCOL['seeds']);parser.add_argument('--excluded',required=True,choices=['(CrNbTaTiZr)C5','(CrHfNbTaZr)C5']);args=parser.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    seed=args.seed
    inp=P/'inputs'
    feat=pd.read_csv(inp/'element_features.csv',index_col='element')
    lookup={e:r.to_numpy(np.float32) for e,r in feat.iterrows()}
    pool=pd.read_csv(inp/'frozen_scores_3301.csv',usecols=['Composition','n_metals'])
    data=pd.read_csv(inp/'hec5_split.csv')
    reference=data[data.split.eq('HEC5 training')].copy()
    val=data[data.split.eq('HEC5 holdout guard')].copy()
    removed={metals(args.excluded)}
    assert len(reference)==490 and len(val)==55 and not set(val.Composition.map(metals))&removed
    graphs_all=[graph(c,lookup) for c in pool.Composition]
    pool_batches=[Batch.from_data_list(graphs_all[i:i+64]) for i in range(0,len(pool),64)]
    xpool=np.stack([baseline(c,lookup) for c in pool.Composition])
    def predict(model,batches):
        with torch.no_grad():return torch.cat([model(b).view(-1) for b in batches]).numpy()
    val_batch=Batch.from_data_list([graph(c,lookup) for c in val.Composition])
    targets=val.EFA.to_numpy()
    for arm,train in [('F',reference[~reference.Composition.map(metals).isin(removed)])]:
        dest=OUT/f'{args.excluded}_{seed}';dest.mkdir(parents=True,exist_ok=True)
        if (dest/'frozen.json').exists():continue
        assert len(train)==489
        gs=[graph(c,lookup) for c in train.Composition]
        tx=torch.stack([g.x for g in gs]);ta=torch.stack([g.edge_attr for g in gs]);ty=torch.tensor(train.EFA.to_numpy(),dtype=torch.float32)
        cached={}
        def batch(ids):
            n=len(ids)
            if n not in cached:
                es=gs[0].edge_index
                ei=(es[:,None,:]+(6*torch.arange(n))[None,:,None]).reshape(2,-1)
                cached[n]=(ei,torch.arange(n).repeat_interleave(6))
            ei,idx=cached[n]
            return SimpleNamespace(x=tx[ids].reshape(-1,35),edge_index=ei,edge_attr=ta[ids].reshape(-1,1),batch=idx)
        example=torch.tensor([0,3,1]);native=Batch.from_data_list([gs[i] for i in example.tolist()])
        for k in ['x','edge_index','edge_attr','batch']:
            a,b=getattr(native,k),getattr(batch(example),k)
            torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
        assert torch.isfinite(tx[:,:,:-1]).all() and torch.isfinite(ta).all()
        best=None;best_state=None;history=[];t0=time.monotonic()
        for lr in PROTOCOL['learning_rates']:
            seed_all(seed);model=DeployedEncoder()
            optimizer=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=1e-6)
            generator=torch.Generator().manual_seed(seed)
            score_lr=float('inf');stale=0
            for epoch in range(1,301):
                model.train()
                for ids in torch.randperm(len(train),generator=generator).split(32):
                    optimizer.zero_grad(set_to_none=True)
                    loss=torch.nn.functional.smooth_l1_loss(model(batch(ids)).view(-1),ty[ids])
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
                if epoch%5:continue
                model.eval();pred=predict(model,[val_batch]);mae=float(np.mean(abs(pred-targets)))
                if not math.isfinite(mae):raise ValueError((arm,seed,lr,epoch,mae))
                history.append(dict(lr=lr,epoch=epoch,holdout_mae=mae))
                if mae<score_lr:score_lr=mae;stale=0
                else:stale+=1
                key=(mae,epoch,lr)
                if best is None or key<best:best=key;best_state=deepcopy(model.state_dict())
                if stale>=12:break
            print(arm,seed,lr,epoch,score_lr,flush=True)
        model.load_state_dict(best_state);model.eval()
        preds=pool.copy();preds['gnn']=predict(model,pool_batches)
        torch.save(best_state,dest/'gnn.pt')
        valpred=pd.DataFrame({'Composition':val.Composition,'actual':targets,'gnn':predict(model,[val_batch])})
        xtrain=np.stack([baseline(c,lookup) for c in train.Composition])
        xval=np.stack([baseline(c,lookup) for c in val.Composition])
        for label,est in [('ridge',make_pipeline(StandardScaler(),Ridge(alpha=1.0))),
                          ('forest',RandomForestRegressor(n_estimators=300,max_features=1.0,min_samples_leaf=1,random_state=seed,n_jobs=1))]:
            est.fit(xtrain,train.EFA);joblib.dump(est,dest/(label+'.joblib'),compress=3)
            preds[label]=est.predict(xpool);valpred[label]=est.predict(xval)
        preds.to_csv(dest/'predictions_3301.csv',index=False,float_format='%.17g')
        valpred.to_csv(dest/'hec5_holdout.csv',index=False);pd.DataFrame(history).to_csv(dest/'selection_history.csv',index=False)
        files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(dest.iterdir()) if f.is_file() and f.name!='frozen.json'}
        (dest/'frozen.json').write_text(json.dumps(dict(seed=seed,arm=arm,n_train=len(train),best_val_mae=best[0],epoch=best[1],lr=best[2],sha256=files),indent=2))
        print('frozen',arm,seed,round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':main()
