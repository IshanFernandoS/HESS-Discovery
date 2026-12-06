"""Plot the deposited source data for Figs. 1-4 (panel layout of the published figures is not reproduced).

Usage: python reproduce_source_figures.py
Output: reproduced_figures/
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reproduced_figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
    'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42,
    'xtick.direction':'in','ytick.direction':'in'})
TEAL='#21918c'; PURPLE='#440154'; GREY='#a5adb2'

def read(p): return pd.read_csv(ROOT/p)
def style(ax):
    ax.grid(True,color='#e6ebee',linewidth=.5,zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(top=True,right=True)
    for spine in ax.spines.values(): spine.set_color('#667079')
def save(fig,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    pool=read('screening/frozen_scores_3301.csv')
    counts=pool.groupby('n_metals').size()
    fig,ax=plt.subplots(figsize=(4,3)); y=np.arange(7)
    ax.barh(y,counts.to_numpy(),color=plt.cm.viridis(np.linspace(.05,.9,7)),zorder=3)
    ax.set_yticks(y,[f'HEC{int(n)}' for n in counts.index]);ax.invert_yaxis()
    ax.set_xlabel('Equimolar candidate compositions');style(ax)
    save(fig,'figure1_candidate_counts')

    eds=read('data/experimental/TableS12_matrix_composition.csv').set_index('Specimen')
    metals=['Hf','Mo','Nb','Ta','Ti','V','W','Zr','Re','Sc','Y']
    fig,axes=plt.subplots(2,3,figsize=(9,5),sharey=True)
    for ax,(sample,row) in zip(axes.flat,eds.iterrows()):
        for i,e in enumerate(metals):
            v=row[e+'_source_ratio'];sd=row[e+'_ratio_SD']
            if pd.isna(v): continue
            nb=row[e+'_category']=='near_background_Y'
            col=plt.cm.viridis(i/10)
            ax.errorbar(i,v,yerr=sd if pd.notna(sd) else None,fmt='o',ms=4,
                        mfc='white' if nb else col,mec=col,ecolor=col,capsize=2)
            if nb: ax.annotate('NB',(i,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=6)
        ax.axhline(1,color=GREY,ls='--',lw=.8)
        ax.set_xticks(range(11),metals,rotation=45);ax.set_title(sample);style(ax)
        ax.set_ylim(-.06,1.65)
    for ax in axes[:,0]:ax.set_ylabel('Matrix-to-nominal cation ratio')
    fig.tight_layout();save(fig,'figure2_matrix_compositions')

    a=read('data/figure3/Figure3A_plotted_data.csv')
    fields=['joint_selection_index_normalized','GNN_predicted_EFA_raw_inverse_eV_per_atom','filter1_support_B_raw']
    labels=['Joint-selection index, I','Predicted EFA, (eV atom$^{-1}$)$^{-1}$','Filter-1 support, B']
    fig,axes=plt.subplots(1,3,figsize=(9,2.6),sharey=True)
    for ax,field,label in zip(axes,fields,labels):
        for r in a.to_dict('records'):
            col=plt.cm.viridis(Normalize(5,11)(r['n_metals']))
            marker='o' if r['cohort']=='new' else ('D' if 'Cr' in r['endpoint_classification'] else 's')
            ax.scatter(r[field],r['matrix_ratio'],s=30,marker=marker,edgecolor=col,
                       facecolor=col if r['cohort']=='new' else 'none',zorder=3)
        ax.set_xlabel(label);style(ax)
    axes[0].set_ylabel('Matrix-to-nominal retention ratio')
    fig.tight_layout();save(fig,'figure3A_retention')

    profiles=read('data/figure3/Figure3B_plotted_cation_profiles.csv')
    frozen=read('data/figure3/Figure3B_plotted_frozen_scores.csv').set_index('record_id')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8,5),gridspec_kw={'width_ratios':[4,1]},sharey=True)
    samples=list(profiles['sample'].drop_duplicates())
    for i,s in enumerate(samples):
        g=profiles[profiles['sample']==s];col=plt.cm.viridis(Normalize(5,11)(g.n_metals.iloc[0]))
        ax.hlines(i,g.ratio.min(),g.ratio.max(),color=col,lw=1)
        ax.scatter(g.ratio,np.repeat(i,len(g)),s=18,color=col,zorder=3)
        bx.barh(i,float(frozen.loc[s,'sequential_index']),color=col,height=.55,zorder=3)
    ax.set_yticks(range(len(samples)),samples);ax.invert_yaxis();ax.axvline(1,ls='--',color=GREY,lw=.8)
    ax.set_xlabel('Matrix-to-nominal cation ratio');bx.set_xlabel('Joint index, I')
    for x in [ax,bx]:style(x)
    fig.tight_layout();save(fig,'figure3B_complete_vectors')

    passes=read('data/figure4/query_indices_by_pass.csv')
    summary=read('data/figure4/paired_delta_summary.csv').set_index('pair')
    fig,axes=plt.subplots(2,1,figsize=(5,4),sharex=True)
    bins=np.linspace(-1.1,1.1,56)
    for ax,key,col in zip(axes,['HEC9','HEC10'],[TEAL,'#31688e']):
        ax.hist(passes['delta_I_'+key],bins=bins,color=col,alpha=.8,zorder=3)
        ax.axvline(0,ls='--',lw=.8,color=GREY)
        ax.axvline(summary.loc[key,'delta_median'],color=PURPLE,lw=1)
        ax.set_title(key+' matched pair; all 5,000 passes');ax.set_ylabel('Pass count');style(ax)
    axes[-1].set_xlabel('Delta I (Sc-containing minus Y-containing)')
    fig.tight_layout();save(fig,'figure4A_all_dropout_passes')

    b=read('data/figure4/panelB_summary_derived.csv')
    fig,ax=plt.subplots(figsize=(6,3.6)); yy=np.arange(len(b))
    pos=b.index_higher_draws.to_numpy()/200*100
    neg=b.EFA_higher_draws.to_numpy()/200*100
    tie=b.tied_draws.to_numpy()/200*100
    ax.barh(yy,neg,left=-neg-tie/2,color=PURPLE,label='EFA percentile favoured')
    ax.barh(yy,tie,left=-tie/2,color='#d8dee3',label='Tie')
    ax.barh(yy,pos,left=tie/2,color=TEAL,label='Joint index favoured')
    ax.set_yticks(yy,b.condition);ax.invert_yaxis();ax.axvline(0,color=GREY,lw=.8)
    ax.set_xlabel('Percentage of candidate-pool draws (200 per condition)')
    ax.set_ylabel('Omitted sample / full cohort');style(ax)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,fontsize=7)
    fig.tight_layout();save(fig,'figure4B_candidate_pool_fractions')

    fig,ax=plt.subplots(figsize=(8,2.7))
    names=['HEC9 Sc','HEC10 Re+Sc','HEC10 Sc+Y']
    for i,s in enumerate(names):
        row=eds.loc[s]
        for j,e in enumerate(metals[:8]):
            ax.errorbar(row[e+'_source_ratio'],i+(j-3.5)*.035,xerr=row[e+'_ratio_SD'],
                        fmt='o',ms=3,color=GREY,capsize=2,elinewidth=.7)
        ax.errorbar(row.Sc_source_ratio,i,xerr=row.Sc_ratio_SD,fmt='o',color=TEAL,ms=5,capsize=3,zorder=4)
        if s=='HEC10 Re+Sc':
            ax.errorbar(row.Re_source_ratio,i,xerr=row.Re_ratio_SD,fmt='s',color=PURPLE,ms=5,capsize=3,zorder=4)
        if s=='HEC10 Sc+Y':
            ax.errorbar(row.Y_source_ratio,i,xerr=row.Y_ratio_SD,fmt='s',mfc='white',mec=PURPLE,
                        ecolor=PURPLE,ms=5,capsize=3,zorder=4)
            ax.annotate('Y near background',(row.Y_source_ratio,i),xytext=(8,-14),textcoords='offset points',fontsize=7)
    ax.set_yticks(range(3),names);ax.invert_yaxis();ax.set_ylim(2.45,-.45)
    ax.axvline(1,ls='--',color=GREY,lw=.8);ax.set_xlabel('Matrix-to-nominal cation ratio (EDS)');style(ax)
    fig.tight_layout();save(fig,'figure4C_matrix_ratios')
    print('Source-data figures written to',OUT)

if __name__=='__main__':main()
