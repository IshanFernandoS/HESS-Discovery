"""Retrospective baselines using the frozen HEC universe and reported retention endpoints."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,sys,itertools,hashlib,time,math
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr,kendalltau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
DATA=Path(os.environ.get('HEC_DATA1_SCREENING',str(PROJECT/'reproducibility/source_data/Supplementary_Data_1/screening')))
CUTS=np.linspace(.05,.50,40);F0=.075625
PRINCIPAL=['Joint index','Raw EFA','EFA percentile','Basin support','Basin percentile','Arithmetic mean','Geometric mean','Harmonic mean','Minimum percentile','Maximum percentile','Rank product','Reversed sequence','Simultaneous intersection','EFA matched-budget frequency']
def qr(x):return (rankdata(-np.round(np.asarray(x),8),method='average')-.5)/len(x)
def ordered_fraction(scores,k):
    v=np.round(np.asarray(scores),8);above=rankdata(-v,method='min')-1;ties=rankdata(-v,method='max')-above
    return np.clip((k-above)/ties,0,1)
def seq(a,b):
    count=np.zeros(len(a));sizes=[];q=qr(a)
    for cut in CUTS:
        idx=np.flatnonzero(q<=cut);numbers=np.zeros(40)
        if len(idx):
            flags=qr(b[idx])[:,None]<=CUTS
            count[idx]+=flags.sum(1);numbers=flags.sum(0)
        sizes.extend(numbers)
    return (count/1600-F0)/(1-F0),np.array(sizes)
def matched_frequency(scores,budgets):
    return np.mean([ordered_fraction(scores,k) for k in budgets],axis=0)
def build_methods():
    p=pd.read_csv(DATA/'frozen_scores_3301.csv',float_precision='round_trip')
    out=p[['Composition','n_metals']].copy()
    for name,col in [('Raw EFA','EFA_raw'),('EFA percentile','EFA_percentile'),('Basin support','B_raw'),('Basin percentile','Filter1_percentile'),('Joint index','sequential_index'),('EFA threshold frequency','EFA_threshold_frequency'),('EFA matched-budget frequency','EFA_matched_budget_raw_frequency'),('Basin threshold frequency','Filter1_threshold_frequency')]:out[name]=p[col]
    b,e=p.Filter1_percentile.to_numpy(),p.EFA_percentile.to_numpy()
    out['Arithmetic mean']=(b+e)/2;out['Borda']=out['Arithmetic mean']
    out['Geometric mean']=np.sqrt(b*e);out['Harmonic mean']=2*b*e/(b+e)
    out['Minimum percentile']=np.minimum(b,e);out['Maximum percentile']=np.maximum(b,e)
    out['Rank product']=-(1-b)*(1-e)
    for w in np.arange(0,1.0001,.05):out[f'Weighted basin {w:.2f}']=w*b+(1-w)*e
    maxerr=[];budgetrows=[]
    for n,g in p.groupby('n_metals'):
        ix=g.index;qB=qr(g.B_raw);qE=qr(g.EFA_raw)
        np.testing.assert_allclose(1-qB,g.Filter1_percentile,rtol=0,atol=1e-12)
        np.testing.assert_allclose(1-qE,g.EFA_percentile,rtol=0,atol=1e-12)
        I,sizes=seq(g.B_raw.to_numpy(),g.EFA_raw.to_numpy());maxerr.extend(I-g.sequential_index.to_numpy())
        reversedI,rev_sizes=seq(g.EFA_raw.to_numpy(),g.B_raw.to_numpy());out.loc[ix,'Reversed sequence']=reversedI
        out.loc[ix,'Simultaneous intersection']=(np.mean(qB[:,None]<=CUTS,axis=1)*np.mean(qE[:,None]<=CUTS,axis=1)-F0)/(1-F0)
        for label,first,second in [('Original',g.B_raw.to_numpy(),g.EFA_raw.to_numpy()),('Reversed',g.EFA_raw.to_numpy(),g.B_raw.to_numpy())]:
            keep=qr(first)<=.30;sel=np.zeros(len(g),bool);sel[keep]=qr(second[keep])<=.50;out.loc[ix,label+' fixed 0.30 0.50']=sel.astype(float)
        for a,t in [(.10,.50),(.30,.30),(.50,.50),(.50,.10)]:
            keep=qB<=a;sel=np.zeros(len(g),bool);sel[keep]=qr(g.EFA_raw.to_numpy()[keep])<=t
            out.loc[ix,f'Fixed {a:.2f} {t:.2f}']=sel.astype(float)
        for label in ['EFA percentile','Basin percentile','Arithmetic mean','Minimum percentile','Reversed sequence','Simultaneous intersection']:
            out.loc[ix,label+' matched-budget integration']=matched_frequency(out.loc[ix,label],sizes)
        ref=g.reference_sequential_selected.sum()
        for label in ['EFA percentile','Basin percentile','Arithmetic mean','Minimum percentile','Reversed sequence','Simultaneous intersection']:
            out.loc[ix,label+' matched reference allocation']=ordered_fraction(out.loc[ix,label],ref)
        for a,t,k in zip(np.repeat(CUTS,40),np.tile(CUTS,40),sizes):budgetrows.append(dict(order=n,alpha=a,eta=t,original_budget=k))
    err=np.array(maxerr);assert np.max(abs(err))<2e-12
    recon=dict(n_candidates=len(p),max_absolute_error=float(abs(err).max()),mean_absolute_error=float(abs(err).mean()),mismatches_at_2e_minus12=int((abs(err)>2e-12).sum()))
    for col in p:
        if col.startswith('negative_') or col in ['simple_chemistry','Y_absence']:out[col]=p[col]
    out.to_csv(ROOT/'candidate_scores.csv',index=False,float_format='%.17g')
    pd.DataFrame(budgetrows).to_csv(ROOT/'original_budgets.csv',index=False)
    (ROOT/'reproduction.json').write_text(json.dumps(recon,indent=2))
    eq={'Borda and arithmetic mean':'identical score vectors','geometric mean and favourable product':'strictly monotone transforms','simultaneous intersection C3 and C6':'same independent ranks and 1600-event indicator sum','EFA raw and EFA percentile within order':'same rank unless eight-decimal rounding alters a raw near tie','fixed original and original 0.30 0.50':'same binary selector'}
    (ROOT/'equivalences.json').write_text(json.dumps(eq,indent=2));return p,out

def pair_counts(x,y,order=None,mode='all'):
    i,j=np.triu_indices(len(x),1);dx=np.round(np.asarray(x)[i]-np.asarray(x)[j],12);dy=np.round(np.asarray(y)[i]-np.asarray(y)[j],12)
    mask=np.ones(len(i),bool)
    if order is not None and mode!='all':mask=(order[i]==order[j]) if mode=='same' else (order[i]!=order[j])
    dx,dy=dx[mask],dy[mask];valid=dy!=0
    correct=int(((dx*dy)>0).sum());wrong=int(((dx*dy)<0).sum());predties=int(((dx==0)&valid).sum())
    return dict(pairs=len(dx),experimental_ties=int((~valid).sum()),prediction_ties=int((dx==0).sum()),prediction_ties_nontied_outcomes=predties,correct=correct,incorrect=wrong,concordance_half_credit=(correct+.5*predties)/valid.sum() if valid.sum() else np.nan)
def metrics(x,y,order):
    x=np.asarray(x);y=np.asarray(y);r=spearmanr(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
    k=kendalltau(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
    weights=ordered_fraction(x,1);best=y==y.max()
    return dict(n=len(y),unique_predictions=len(np.unique(np.round(x,12))),spearman=r,kendall_tau_b=k,top_expected_retention=float(weights@y),top_best_outcome_allocation=float(weights[best].sum()),**pair_counts(x,y,order))
def cohorts(r):
    cv=r.same_scope_complete_vector_available.astype(bool)
    yield 'primary_complete_vector',r[cv],'r_min'
    yield 'new_six',r[r.this_work],'r_min'
    yield 'literature_six',r[~r.this_work],'r_min'
    yield 'pooled_reports',r,'r_min'
    yield 'Y_free_reports',r[r.Y_present==0],'r_min'
    yield 'Y_bearing_reports',r[r.Y_present==1],'r_min'
    yield 'new_Y_free',r[r.this_work & r.Y_present.eq(0)],'r_min'
    cr=r.Composition.str.contains('Cr')
    yield 'Cr_containing_reports',r[cr],'r_min'
    yield 'Cr_free_reports',r[~cr],'r_min'
    yield 'complete_vector_Y_free',r[cv & (r.Y_present==0)],'r_min'
    yield 'complete_vector_evenness',r[cv],'N_eff_over_n'
    yield 'available_evenness',r[r.N_eff_over_n.notna()],'N_eff_over_n'
    for n,g in r.groupby('n_metals'):yield 'order_'+str(int(n)),g,'r_min'
    # Average repeated-chemistry outcomes. G3 spans the duplicate chemistry's two sources.
    agg={c:'first' for c in r if c!='Composition'}
    agg.update(r_min='mean',N_eff_over_n='mean',sample=lambda v:';'.join(v))
    yield 'distinct_chemistry_mean',r.groupby('Composition',as_index=False).agg(agg),'r_min'
def main():
    start=time.monotonic();pool,scores=build_methods();methods=[c for c in scores if c not in ['Composition','n_metals']]
    records=pd.read_csv(DATA/'retention_records.csv',float_precision='round_trip')
    records=records.drop(columns=[c for c in methods if c in records],errors='ignore').merge(scores,on=['Composition','n_metals'],validate='many_to_one')
    assert len(records)==12 and records.Composition.nunique()==11
    records.to_csv(ROOT/'per_record_scores.csv',index=False)
    rows=[];pairs=[]
    for variant in ['numeric_Y','Y_near_background_tied']:
        rec=records.copy()
        if variant!='numeric_Y':rec.loc[rec.this_work & rec.Y_present.eq(1),'r_min']=0
        for cohort,g,endpoint in cohorts(rec):
            for method in methods:
                y=g[endpoint].to_numpy();x=g[method].to_numpy();order=g.n_metals.to_numpy()
                row=dict(variant=variant,cohort=cohort,endpoint=endpoint,method=method,n_unique_chemistries=g.Composition.nunique(),n_source_dependence_groups=g.dependency_group.nunique(),**metrics(x,y,order));rows.append(row)
                if method in PRINCIPAL:
                    for mode in ['same','different']:pairs.append(dict(variant=variant,cohort=cohort,endpoint=endpoint,method=method,pair_scope=mode,**pair_counts(x,y,order,mode)))
    perf=pd.DataFrame(rows);perf.to_csv(ROOT/'cohort_metrics.csv',index=False);pd.DataFrame(pairs).to_csv(ROOT/'pairwise_by_scope.csv',index=False)
    perf.to_csv(PROJECT/'tables/baseline_all_cohorts.csv',index=False)
    perf[(perf.method.isin(PRINCIPAL)) & perf.variant.eq('numeric_Y')].to_csv(PROJECT/'tables/baseline_principal_comparisons.csv',index=False)
    chem=next(g for name,g,ep in cohorts(records) if name=='distinct_chemistry_mean')
    pairrows=[]
    for a,b in itertools.combinations(range(len(chem)),2):
        aa,bb=chem.iloc[a],chem.iloc[b];z=dict(A=aa['sample'],B=bb['sample'],composition_A=aa.Composition,composition_B=bb.Composition,same_order=aa.n_metals==bb.n_metals,delta_retention=aa.r_min-bb.r_min)
        for method in PRINCIPAL:
            delta=aa[method]-bb[method];z[method+'_delta']=delta;z[method+'_credit']=float(np.sign(delta*z['delta_retention'])*.5+.5) if z['delta_retention'] else np.nan
        pairrows.append(z)
    pairtable=pd.DataFrame(pairrows);pairtable.to_csv(ROOT/'chemistry_pairs.csv',index=False)
    assert pairtable.same_order.sum()==10
    pairtable[pairtable.same_order].to_csv(ROOT/'ten_same_order_chemistry_pairs.csv',index=False)
    disagreement=[]
    for a,b in itertools.combinations(PRINCIPAL,2):
        da=pairtable[a+'_delta'];db=pairtable[b+'_delta'];valid=pairtable.delta_retention.ne(0)
        reversal=(da*db)<0
        disagreement.append(dict(method_A=a,method_B=b,strict_reversals=int(reversal.sum()),A_correct=int(((da*pairtable.delta_retention>0)&reversal).sum()),B_correct=int(((db*pairtable.delta_retention>0)&reversal).sum()),A_ties=int((da==0).sum()),B_ties=int((db==0).sum())))
    pd.DataFrame(disagreement).to_csv(ROOT/'method_disagreement_matrix.csv',index=False)
    sensitivity=[]
    for scope,column in [('chemistry','Composition'),('source_dependence_group','dependency_group'),('source_publication','source')]:
        for omitted in records[column].unique():
            g=records[records[column]!=omitted]
            for label,h,endpoint in [('pooled_reports',g,'r_min'),('primary_complete_vector',g[g.same_scope_complete_vector_available],'r_min')]:
                for method in PRINCIPAL:
                    z=metrics(h[method],h[endpoint],h.n_metals.to_numpy());z.update(scope=scope,omitted=omitted,cohort=label,method=method);sensitivity.append(z)
    pd.DataFrame(sensitivity).to_csv(ROOT/'leave_group_out.csv',index=False)
    # Exact ordered source-group resampling (4^4=256 for pooled; 2^2=4 primary).
    bs=[];bsd=[]
    for cohort,rec in [('pooled_reports',records),('primary_complete_vector',records[records.same_scope_complete_vector_available])]:
        groups=sorted(rec.dependency_group.unique());indices=[np.flatnonzero(rec.dependency_group.to_numpy()==k) for k in groups];support=list(itertools.product(range(len(groups)),repeat=len(groups)))
        base={m:perf[(perf.variant=='numeric_Y') & (perf.cohort==cohort) & (perf.method==m)].iloc[0].spearman for m in PRINCIPAL}
        diffs={m:[] for m in PRINCIPAL if m!='Joint index'}
        for serial,draw in enumerate(support):
            ix=np.concatenate([indices[i] for i in draw]);g=rec.iloc[ix];joint=spearmanr(g['Joint index'],g.r_min).statistic if g['Joint index'].nunique()>1 else np.nan
            for m in diffs:
                rr=spearmanr(g[m],g.r_min).statistic if g[m].nunique()>1 else np.nan;diffs[m].append(joint-rr)
                bsd.append(dict(cohort=cohort,draw=serial,method=m,delta_rho=joint-rr,unique_source_groups=len(set(draw)),n_records=len(g)))
        for m,arr in diffs.items():
            z=np.asarray(arr);v=z[np.isfinite(z)];q=np.percentile(v,[2.5,50,97.5])
            bs.append(dict(cohort=cohort,method=m,n_groups=len(groups),ordered_draws=len(support),distinct_count_vectors=math.comb(2*len(groups)-1,len(groups)),finite_draws=len(v),deterministic_delta=base['Joint index']-base[m],delta_p025=q[0],delta_median=q[1],delta_p975=q[2],fraction_positive=np.mean(v>0),fraction_zero=np.mean(abs(v)<1e-12)))
    pd.DataFrame(bs).to_csv(ROOT/'source_group_resampling_summary.csv',index=False);pd.DataFrame(bsd).to_csv(ROOT/'source_group_resampling_draws.csv',index=False)
    budgets=[]
    for label,rec,endpoint in [('primary_complete_vector',records[records.same_scope_complete_vector_available],'r_min'),('pooled_reports',records,'r_min'),('distinct_chemistry_mean',chem,'r_min')]:
        for method in PRINCIPAL:
            for k in range(1,len(rec)+1):budgets.append(dict(cohort=label,method=method,k=k,n=len(rec),expected_selected_retention=ordered_fraction(rec[method],k)@rec[endpoint]/k))
    pd.DataFrame(budgets).to_csv(ROOT/'cohort_selection_budgets.csv',index=False)
    plot(perf,PRINCIPAL)
    (ROOT/'input_hashes.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [DATA/'frozen_scores_3301.csv',DATA/'retention_records.csv']},indent=2))
    primary=perf.query('cohort=="primary_complete_vector" and variant=="numeric_Y"').set_index('method');pooled=perf.query('cohort=="pooled_reports" and variant=="numeric_Y"').set_index('method')
    same=pd.read_csv(ROOT/'ten_same_order_chemistry_pairs.csv')
    lines=['# Screening baseline findings','','Primary cohort has nine complete-vector minima, representing nine unique chemistries from two source-dependence groups. The mixed pooled cohort has 12 reports, 11 chemistries and four conservative dependence groups. Three Cr-specific reports supply a different endpoint. Eleven reports have evenness values, including two reports with distinct local vectors for the same HEC5 chemistry.','','| Method | Primary nine rho | Pooled 12 rho |','|---|---:|---:|']
    for m in PRINCIPAL:lines.append(f'| {m} | {primary.at[m,"spearman"]:.6f} | {pooled.at[m,"spearman"]:.6f} |')
    lines+=['',f'The ten distinct same-order chemistry pairs have EFA half-credit sum {same["Raw EFA_credit"].sum():.1f}/10 and joint-index half-credit sum {same["Joint index_credit"].sum():.1f}/10. Detailed pair scores are in ten_same_order_chemistry_pairs.csv.','',f'Original indices reproduce for all 3301 candidates to maximum absolute error {json.loads((ROOT/"reproduction.json").read_text())["max_absolute_error"]:.3g}.','', 'Arithmetic mean and Borda give identical rankings. Geometric mean is monotonic in the favourable percentile product. C3 and C6 use identical independent rank thresholds and are mathematically equivalent. These count as alternative representations, rather than independent demonstrations.','', 'Exact source-group resampling has only four ordered draws for the primary two-group cohort and 256 draws with 35 count patterns for the mixed four-group cohort. Its quantiles describe perturbations of the observed groups and provide limited population-inference support.','',f'Execution time was {time.monotonic()-start:.1f} s.']
    (ROOT/'FINDINGS.md').write_text('\n'.join(lines),encoding='utf8')
    print('\n'.join(lines[:22]));print('finished in',time.monotonic()-start,'seconds')

def plot(perf,methods):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42})
    figdir=PROJECT/'figures';figdir.mkdir(exist_ok=True)
    main=['Raw EFA','EFA percentile','Basin support','Basin percentile','Arithmetic mean','Geometric mean','Harmonic mean','Minimum percentile','Rank product','Simultaneous intersection','Reversed sequence','Joint index']
    def draw(ax,cohort,letter):
        for variant,marker,color in [('numeric_Y','o','#21918c'),('Y_near_background_tied','s','#3b528b')]:
            g=perf[(perf.cohort==cohort)&(perf.variant==variant)].set_index('method').loc[main]
            ax.scatter(g.spearman,np.arange(len(main)),s=18,marker=marker,color=color,label='Reported outcomes' if variant=='numeric_Y' else 'Near-background Y tied')
        ax.set_yticks(np.arange(len(main)),main);ax.invert_yaxis();ax.set_xlim(-1.03,1.03);ax.axvline(0,lw=.7,color='.6');ax.xaxis.grid(True,color='.92');ax.set_axisbelow(True);ax.set_xlabel('Spearman rank correlation');ax.set_title(letter+'  '+('Complete vectors (n = 9)' if cohort=='primary_complete_vector' else 'Mixed endpoints (n = 12)'),loc='left',fontsize=9)
    fig,axes=plt.subplots(1,2,figsize=(8.8,4.1),layout='constrained');draw(axes[0],'primary_complete_vector','A');draw(axes[1],'pooled_reports','B');axes[0].legend(fontsize=6.5,frameon=False,loc='lower left')
    for ext in ['pdf','svg','png']:fig.savefig(figdir/f'baseline_comparison.{ext}',dpi=600)
    plt.close(fig)
    for letter,cohort in [('A','primary_complete_vector'),('B','pooled_reports')]:
        fig,ax=plt.subplots(figsize=(4.6,4.1),layout='constrained');draw(ax,cohort,letter)
        for ext in ['pdf','svg','png']:fig.savefig(figdir/f'baseline_panel{letter}.{ext}',dpi=600)
        plt.close(fig)
    g=perf[(perf.variant=='numeric_Y') & perf.cohort.isin(['primary_complete_vector','pooled_reports','new_six','literature_six']) & perf.method.str.startswith('Weighted basin ')]
    g=g.assign(weight=g.method.str.split().str[-1].astype(float));g.to_csv(figdir/'baseline_weighted_source.csv',index=False)
    fig,ax=plt.subplots(figsize=(5.2,3.2),layout='constrained')
    for (cohort,h),col in zip(g.groupby('cohort'),['#440154','#3b528b','#21918c','#73ad38']):ax.plot(h.weight,h.spearman,marker='o',ms=2,lw=1,color=col,label=cohort.replace('_',' '))
    ax.set(xlabel='Fixed basin-percentile weight',ylabel='Spearman rank correlation',ylim=(-1.03,1.03),xlim=(0,1));ax.legend(frameon=False,fontsize=7);ax.grid(color='.93')
    for ext in ['pdf','svg','png']:fig.savefig(figdir/f'baseline_weighted_sensitivity.{ext}',dpi=600)
    plt.close(fig)
    perf[(perf.method.isin(main)) & perf.cohort.isin(['primary_complete_vector','pooled_reports'])].to_csv(figdir/'baseline_comparison_source.csv',index=False)
if __name__=='__main__':main()
