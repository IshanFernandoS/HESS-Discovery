# Archived source-panel names are retained for input compatibility.
# Numerical source exports and assembly scope are described in docs/reproducibility.md.
"""Plot the deposited source data for Figs. 1-4 and S13 (individual panel exports).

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


def composition_paths():
    nodes = read('data/figure4/Figure4C_composition_paths.csv').set_index('node_id')
    order = nodes.cation_order
    y = (nodes.groupby('cation_order').display_order.transform('size') + 1) / 2 - nodes.display_order
    fig, ax = plt.subplots(figsize=(9, 3.6))
    fig.subplots_adjust(left=.05, right=.98, top=.92, bottom=.36)
    ax.axvspan(7.65, 8.35, color='#f0f2f4', lw=0)
    for child, row in nodes.dropna(subset=['parent_node_ids']).iterrows():
        for parent in row.parent_node_ids.split(';'):
            highlighted = bool(row.highest_index_path and nodes.at[parent, 'highest_index_path'])
            ax.annotate('', xy=(order[child], y[child]), xytext=(order[parent], y[parent]),
                        arrowprops=dict(arrowstyle='-|>', shrinkA=6, shrinkB=6,
                                        color='#515a62' if highlighted else '#c0c8d0',
                                        lw=1.5 if highlighted else .8))
    markers = {
        'square': ('s', 'In phase-calibration set'),
        'circle': ('o', 'Outside calibration set; no new characterization'),
        'upward_triangle': ('^', 'All nominal cations detected'),
        'downward_triangle': ('v', 'Y near background'),
        'cross': ('X', 'Processing-censored'),
    }
    lower = -.075625 / (1 - .075625)
    norm = Normalize(lower, 1)
    handles = []
    for key, group in nodes.groupby('marker', sort=False):
        marker, label = markers[key]
        ax.scatter(group.cation_order, y.loc[group.index], c=group.joint_selection_index,
                   norm=norm, cmap='viridis', marker=marker, s=65, ec='#374047', lw=.7, zorder=3)
        handles.append(Line2D([], [], ls='', marker=marker, mfc='#d1d4d5', mec='#374047', label=label))
    for node, row in nodes.iterrows():
        label = row.label.replace('Mo+V+W+', 'Mo+V+W\n+')
        ax.annotate(label, (order[node], y[node]), xytext=(0, 7), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8,
                    bbox=dict(facecolor='#f0f2f4' if order[node] == 8 else 'white',
                              edgecolor='none', pad=.3))
    ax.set(xlim=(4.65, 11.38), ylim=(-1.32, 1.70), yticks=[])
    ax.set_xticks(range(5, 12), [f'HEC{i}' for i in range(5, 12)])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles.append(Line2D([], [], color='#515a62', lw=1.5, label='Highest-index path shown'))
    fig.legend(handles=handles, loc='lower right', bbox_to_anchor=(.99, .02),
               ncol=2, fontsize=7.5, frameon=False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'),
                      cax=fig.add_axes([.06, .14, .30, .035]), orientation='horizontal')
    cb.set_ticks([lower, 0, .25, .5, .75, 1], labels=['âˆ’0.082', '0', '0.25', '0.50', '0.75', '1.00'])
    cb.ax.tick_params(labelsize=7)
    cb.ax.get_xticklabels()[0].set_ha('right')
    cb.set_label('Joint-selection index, I')
    save(fig, 'figure4C_composition_paths')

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
    for i, (n, t, p) in enumerate(zip(neg, tie, pos)):
        for width, center, color in [(n, -(t+n)/2, 'white'), (t, 0, 'black'), (p, (t+p)/2, 'black')]:
            if width >= 20:
                ax.text(center, i, f'{width:.1f}%', ha='center', va='center', color=color)
    ax.set_yticks(yy,b.condition);ax.invert_yaxis();ax.axvline(0,color=GREY,lw=.8)
    ax.set_xlim(-102, 102); ax.set_xticks([-100, -50, 0, 50, 100])
    ax.set_xlabel('Percentage of candidate-pool draws (200 per condition)')
    ax.set_ylabel('Omitted sample / full cohort');style(ax)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,fontsize=7)
    fig.tight_layout();save(fig,'figureS13_candidate_pool_fractions')

    fig,ax=plt.subplots(figsize=(8,2.7))
    names=['HEC9 Sc','HEC10 Re+Sc','HEC10 Sc+Y']
    for i,s in enumerate(names):
        row=eds.loc[s]
        for j,e in enumerate(metals[:8]):
            ax.errorbar(row[e+'_source_ratio'],i+(j-3.5)*.035,xerr=row[e+'_ratio_SD'],
                        fmt='o',ms=3,color=GREY,capsize=2,elinewidth=.7)
        ax.errorbar(row.Sc_source_ratio,i,xerr=row.Sc_ratio_SD,fmt='o',color=TEAL,ms=5,capsize=3,zorder=4)
        ax.annotate(f'Sc {row.Sc_source_ratio:.2f}', (row.Sc_source_ratio, i),
                    xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7)
        if s=='HEC10 Re+Sc':
            ax.errorbar(row.Re_source_ratio,i,xerr=row.Re_ratio_SD,fmt='s',color=PURPLE,ms=5,capsize=3,zorder=4)
            ax.annotate(f'Re {row.Re_source_ratio:.2f}', (row.Re_source_ratio, i),
                        xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7)
        if s=='HEC10 Sc+Y':
            ax.errorbar(row.Y_source_ratio,i,xerr=row.Y_ratio_SD,fmt='^',mfc='#a0da39',mec=PURPLE,
                        ecolor='#a0da39',ms=5,capsize=3,zorder=4)
            ax.annotate('Y near background',(row.Y_source_ratio,i),xytext=(8,-14),textcoords='offset points',fontsize=7)
    ax.set_yticks(range(3),names);ax.invert_yaxis();ax.set_ylim(2.45,-.45)
    ax.axvline(1,ls='--',color=GREY,lw=.8);ax.set_xlabel('Matrix-to-nominal cation ratio (EDS)');style(ax)
    fig.tight_layout();save(fig,'figure4B_matrix_ratios')
    composition_paths()
    print('Source-data figures written to',OUT)

if __name__=='__main__':main()
