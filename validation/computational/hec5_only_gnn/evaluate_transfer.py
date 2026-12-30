"""Verify all prediction freezes before opening HEC6 targets and computing comparisons."""
import json, hashlib, math
from itertools import combinations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr,kendalltau,rankdata
from sklearn.metrics import mean_absolute_error,r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
P=ROOT/'HEC_next_runs/inputs';OUT=ROOT/'task2'
SEEDS=json.loads((ROOT/'task2_protocol.json').read_text())['seeds']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def qr(val):return (rankdata(-np.round(val,8),method='average')-.5)/len(val)
def screen(score,efa,orders):
    cuts=np.linspace(.05,.50,40);fs=np.zeros(len(orders));selected=np.zeros(len(orders),bool)
    for order in np.unique(orders):
        ix=np.flatnonzero(orders==order);qb=qr(score[ix])
        for alpha in cuts:
            kept=ix[qb<=alpha]
            if len(kept):fs[kept]+=(qr(efa[kept])[:,None]<=cuts[None,:]).sum(axis=1)
        kept=ix[qb<=.30];selected[kept]=qr(efa[kept])<=.50
    return (fs/1600-.075625)/(1-.075625),selected
def top(scores,k):
    v=np.round(scores,8);return v>=np.sort(v)[-k]
def jaccard(a,b):return float((a&b).sum()/(a|b).sum()) if np.any(a|b) else 1.
def main():
    models=['gnn','ridge','forest']
    allpred={};meta=[];globalhash={}
    for arm in 'AB':
        for seed in SEEDS:
            d=OUT/f'{arm}_{seed}';f=d/'frozen.json';entry=json.loads(f.read_text());globalhash[f'{arm}_{seed}']=sha(f)
            for n,h in entry['sha256'].items():assert sha(d/n)==h,(d,n)
            xx=pd.read_csv(d/'predictions_3301.csv',float_precision='round_trip').set_index('Composition')
            assert len(xx)==3301 and xx.index.is_unique
            allpred[arm,str(seed)]=xx[models]
            meta.append({k:v for k,v in entry.items() if k!='sha256'})
        combined=np.stack([allpred[arm,str(s)].to_numpy() for s in SEEDS])
        allpred[arm,'ensemble']=pd.DataFrame(combined.mean(axis=0),index=xx.index,columns=models)
    freeze=OUT/'all_predictions_freeze_10seeds.json'
    if freeze.exists():assert json.loads(freeze.read_text())==globalhash
    else:freeze.write_text(json.dumps(globalhash,indent=2))
    targets=pd.read_csv(P/'hec6_validation_targets.csv').set_index('Composition').Actual_EFA
    assert len(targets)==targets.index.nunique()==22
    archived=pd.read_csv(P/'hec6_nested_grouped_cv.csv').query("row_type=='prediction'").set_index('held_out_composition')
    np.testing.assert_allclose(archived.loc[targets.index].reference_EFA,targets)
    result=[];statistics=[]
    def record(arm,seed,model,prediction):
        v=np.asarray(prediction);actual=targets.to_numpy()
        statistics.append(dict(arm=arm,seed=seed,model=model,n=len(v),MAE=mean_absolute_error(actual,v),R2=r2_score(actual,v),spearman=spearmanr(actual,v).statistic,kendall_tau_b=kendalltau(actual,v).statistic))
        for c,t,x in zip(targets.index,actual,v):result.append(dict(Composition=c,arm=arm,seed=seed,model=model,target=t,prediction=x,residual=x-t,contains_Re='Re' in c))
    for (arm,seed),xx in allpred.items():
        for m in models:record(arm,seed,m,xx.loc[targets.index,m])
    record('archived','grouped','gnn',archived.loc[targets.index,'nested_predicted_EFA'])
    deployed=pd.read_csv(P/'frozen_scores_3301.csv',float_precision='round_trip').set_index('Composition')
    record('archived','deployed','gnn',deployed.loc[targets.index,'EFA_raw'])
    pd.DataFrame(meta).to_csv(OUT/'checkpoint_selection.csv',index=False)
    residuals=pd.DataFrame(result);residuals.to_csv(OUT/'hec6_residuals.csv',index=False)
    residuals.query("contains_Re").to_csv(OUT/'hec6_single_Re.csv',index=False)
    pd.DataFrame(statistics).to_csv(OUT/'hec6_metrics.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(9.0,3.35),sharex=True,sharey=True,layout='constrained')
    ensemble=residuals.query("seed=='ensemble'")
    limits=[min(ensemble.target.min(),ensemble.prediction.min())-3,max(ensemble.target.max(),ensemble.prediction.max())+3]
    for ax,m,title in zip(axes,models,['GNN','Ridge','Random forest']):
        g=ensemble.query('model==@m')
        ax.plot(limits,limits,lw=.8,color='.65',ls='--')
        for arm,col in [('A','#365c8d'),('B','#21918c')]:
            a=g.query('arm==@arm')
            ax.scatter(a.target,a.prediction,s=25,facecolors=(col if arm=='A' else 'none'),edgecolors=col,label=arm,lw=.9)
        ax.set(xlim=limits,ylim=limits,aspect='equal',title=title,xlabel='Reference EFA')
    axes[0].set_ylabel('HEC5-only ensemble EFA');axes[0].legend(title='Training arm',frameon=False)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'hec6_transfer.{ext}',dpi=220)
    plt.close(fig)
    base=pd.read_csv(P/'frozen_scores_3301.csv',float_precision='round_trip').set_index('Composition')
    supp=pd.read_csv(ROOT/'support_inputs/basin_supports.csv',float_precision='round_trip').set_index('Composition').loc[base.index]
    orders=base.n_metals.to_numpy();old=base.EFA_raw.to_numpy()
    index,sel=screen(supp.original.to_numpy(),old,orders)
    np.testing.assert_allclose(index,base.sequential_index,rtol=0,atol=2e-12)
    np.testing.assert_array_equal(sel,base.reference_sequential_selected)
    focus={'9_Re':'(HfMoNbReTaTiVWZr)C9','9_Sc':'(HfMoNbScTaTiVWZr)C9','9_Y':'(HfMoNbTaTiVWYZr)C9','10_ReSc':'(HfMoNbReScTaTiVWZr)C10','10_ReY':'(HfMoNbReTaTiVWYZr)C10','10_ScY':'(HfMoNbScTaTiVWYZr)C10'}
    data=[];tops=[];contr=[];paired=[];sav={};members=[]
    for arm,seed,efa in [('archived','deployed',old)]+[(a,s,xx.loc[base.index,'gnn'].to_numpy()) for (a,s),xx in allpred.items()]:
        for mode in supp.columns:
            I,keep=screen(supp[mode].to_numpy(),efa,orders)
            for n in [9,10]:
                q=orders==n;k=math.ceil(.1*q.sum());t=top(efa[q],k);orig_t=top(old[q],k)
                tI=top(I[q],k);orig_I=top(index[q],k)
                tops.append(dict(arm=arm,seed=seed,filter1=mode,order=n,k=k,efa_top_intersection=(t&orig_t).sum(),efa_top_jaccard=jaccard(t,orig_t),joint_top_n=tI.sum(),joint_top_jaccard=jaccard(tI,orig_I),reference_selected=keep[q].sum(),selected_jaccard=jaccard(sel[q],keep[q]),efa_spearman=spearmanr(efa[q],old[q]).statistic,joint_spearman=spearmanr(I[q],index[q]).statistic))
                for ii in np.flatnonzero(t | tI | orig_t | orig_I):
                    members.append(dict(arm=arm,seed=seed,filter1=mode,order=n,k=k,Composition=base.index[q][ii],in_EFA_top=bool(t[ii]),in_joint_top=bool(tI[ii]),original_EFA_top=bool(orig_t[ii]),original_joint_top=bool(orig_I[ii])))
                if arm=='A':sav[seed,mode,n]=(efa[q],I[q],keep[q])
                elif arm=='B':
                    a,ai,ak=sav[seed,mode,n]
                    paired.append(dict(seed=seed,filter1=mode,order=n,efa_Arm_A_B_rank_rho=spearmanr(a,efa[q]).statistic,efa_top_jaccard=jaccard(top(a,k),t),index_Arm_A_B_rank_rho=spearmanr(ai,I[q]).statistic,index_top_jaccard=jaccard(top(ai,k),tI),reference_selected_jaccard=jaccard(ak,keep[q])))
            for a,b in combinations(focus,2):
                if a.split('_')[0]!=b.split('_')[0]:continue
                ix,j=base.index.get_indexer([focus[a],focus[b]])
                contr.append(dict(arm=arm,seed=seed,filter1=mode,A=a,B=b,delta_EFA=efa[ix]-efa[j],delta_I=I[ix]-I[j]))
            data.append(pd.DataFrame(dict(Composition=base.index,order=orders,arm=arm,seed=seed,filter1=mode,EFA=efa,joint_index=I,reference_selected=keep)))
    pd.concat(data).to_csv(OUT/'rescreen_all_compositions.csv.gz',index=False)
    pd.DataFrame(tops).to_csv(OUT/'top_list_sensitivity.csv',index=False)
    pd.DataFrame(members).to_csv(OUT/'top_list_membership.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired_arm_rank_sensitivity.csv',index=False)
    pd.DataFrame(contr).to_csv(OUT/'focus_contrasts.csv',index=False)
    print(pd.DataFrame(statistics).query("seed in ['ensemble','grouped']").to_string(index=False))
if __name__=='__main__':main()
