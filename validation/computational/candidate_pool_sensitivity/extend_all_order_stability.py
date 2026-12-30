"""Extend all-order candidate-pool stability with a measured runtime gate and fixed seed."""
from pathlib import Path
import json, time, shutil
import numpy as np
import pandas as pd
from numba import njit
from run_pool_analysis import HERE, DATA, all_counts, rankfrac

@njit(cache=True)
def evaluate(b,e,original,pools):
    out=np.empty((len(pools),6))
    for rep in range(len(pools)):
        ix=pools[rep];a=all_counts(b[ix],e[ix]);z=original[ix]
        qa=rankfrac(a);qz=rankfrac(z)
        aa=qa-qa.mean();zz=qz-qz.mean()
        den=np.sqrt(np.sum(aa*aa)*np.sum(zz*zz))
        rho=np.sum(aa*zz)/den if den else np.nan
        k=max(1,int(np.ceil(.1*len(ix))))
        ta=a>=np.sort(a)[-k];tz=z>=np.sort(z)[-k]
        inter=np.sum(ta&tz);union=np.sum(ta|tz)
        out[rep,0]=rho
        out[rep,1]=inter/union
        out[rep,2]=inter/np.sum(tz)
        out[rep,3]=np.mean(a==0)
        out[rep,4]=np.sum(ta)
        out[rep,5]=np.mean(np.abs(a-z))/1600
    return out

def configurations():
    pool=pd.read_csv(DATA/'frozen_scores_3301.csv',float_precision='round_trip')
    result=[]
    for order,g in pool.groupby('n_metals'):
        b=g.B_raw.round(8).to_numpy();e=g.EFA_raw.round(8).to_numpy()
        original=all_counts(b,e);seen=set()
        for fraction in [.1,.25,.5,.75,.9]:
            size=max(3,round(len(g)*fraction))
            if size in seen:continue
            seen.add(size)
            result.append((int(order),fraction,size,b,e,original))
    return result

def summary(d):
    rows=[]
    for (order,fraction),g in d.groupby(['order','fraction']):
        valid=g.rho.dropna()
        rows.append(dict(order=order,fraction=fraction,size=int(g['size'].iloc[0]),replicates=len(g),defined_correlations=len(valid),undefined_fraction=1-len(valid)/len(g),median_rho=valid.median(),rho_p05=valid.quantile(.05),median_jaccard=g.jaccard.median(),jaccard_p05=g.jaccard.quantile(.05),median_zero_fraction=g.zero_fraction.median(),completely_zero_fraction=g.zero_fraction.eq(1).mean(),median_top_budget=g.top_budget.median(),median_top_recovery=g.top_recovery.median(),mean_abs_frequency_shift=g.mean_abs_frequency_shift.mean()))
    result=pd.DataFrame(rows)
    result['descriptive_stability_criterion']=(result.median_rho>=.9)&(result.median_jaccard>=.8)&(result.undefined_fraction<=.05)
    return result

def main():
    configs=configurations();rng=np.random.default_rng(20261221)
    # Warm the implementation before timing to exclude JIT compilation.
    o,f,n,b,e,z=configs[0]
    evaluate(b,e,z,np.arange(n)[None,:])
    measured=[];t0=time.perf_counter()
    for order,fraction,size,b,e,original in configs:
        pools=np.array([rng.choice(len(b),size,replace=False) for _ in range(40)])
        t=time.perf_counter();evaluate(b,e,original,pools)
        measured.append(dict(order=order,fraction=fraction,size=size,seconds_40_draws=time.perf_counter()-t))
    projection=sum(x['seconds_40_draws'] for x in measured)*250
    (HERE/'all_order_extension_benchmark.json').write_text(json.dumps(dict(draws_per_condition=40,projected_10000_seconds=projection,wall_seconds=time.perf_counter()-t0,conditions=measured,maximum_allowed_projected_seconds=480),indent=2))
    print('Projected full extension seconds',projection,flush=True)
    if projection>480:
        print('Projection exceeds eight minutes. Preserving the completed 200-draw analysis.',flush=True)
        return
    rng=np.random.default_rng(20261221);output=[];started=time.perf_counter()
    cache=HERE/'all_order_extension_parts';cache.mkdir(exist_ok=True)
    for order,fraction,size,b,e,original in configs:
        part=cache/f'HEC{order}_{size}.csv'
        if part.exists():
            frame=pd.read_csv(part)
            # Advance the stream identically when resuming completed conditions.
            for i in range(10000):rng.choice(len(b),size,replace=False)
        else:
            arrays=[]
            for first in range(0,10000,200):
                pools=np.array([rng.choice(len(b),size,replace=False) for _ in range(200)])
                arrays.append(evaluate(b,e,original,pools))
            values=np.concatenate(arrays)
            frame=pd.DataFrame(values,columns=['rho','jaccard','top_recovery','zero_fraction','top_budget','mean_abs_frequency_shift'])
            frame.insert(0,'replicate',np.arange(10000));frame.insert(0,'size',size);frame.insert(0,'fraction',fraction);frame.insert(0,'order',order)
            frame.to_csv(part,index=False)
        output.append(frame)
        print(order,fraction,size,len(frame),round(time.perf_counter()-started,2),flush=True)
    frame=pd.concat(output,ignore_index=True)
    assert len(frame)==340000
    for name in ['all_order_pool_stability.csv','all_order_pool_stability_summary.csv']:
        p=HERE/name;backup=HERE/('pilot_200_'+name)
        if not backup.exists():shutil.copy2(p,backup)
    figs=HERE.parent/'figures'
    for p in figs.glob('pool_all_orders*'):
        backup=p.with_name(p.name.replace('pool_','pool_pilot_200_',1))
        if not backup.exists():shutil.copy2(p,backup)
    frame.to_csv(HERE/'all_order_pool_stability.csv',index=False)
    summary(frame).to_csv(HERE/'all_order_pool_stability_summary.csv',index=False)
    (HERE/'all_order_extension_runtime.json').write_text(json.dumps(dict(seed=20261221,draws_per_condition=10000,unique_conditions=len(configs),total_draws=len(frame),seconds=time.perf_counter()-started),indent=2))
    print('FULL EXTENSION COMPLETE',len(frame),flush=True)
if __name__=='__main__':main()
