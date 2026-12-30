"""Publication plots for candidate-universe sensitivity. Source tables accompany each panel."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
FIG=HERE.parent/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','xtick.direction':'in','ytick.direction':'in'})
COL=['#440154','#31688e','#21918c','#5ec962','#d4df37','#727c80']
def save(fig,name):
    for ext in ['svg','pdf','png']:fig.savefig(FIG/('pool_'+name+'.'+ext),dpi=600,bbox_inches='tight',facecolor='white')
def style(ax,letter,title):
    ax.set_title(title,loc='left',pad=9)
    ax.text(-.14,1.05,letter,transform=ax.transAxes,fontweight='bold',fontsize=11)
    ax.grid(axis='y',color='#e5e9eb',linewidth=.5);ax.set_axisbelow(True)
    ax.tick_params(top=True,right=True)
def panel(ax,which):
    if which=='A':
        d=pd.read_csv(HERE/'random_reduction_summary.csv').query("kind=='fraction'").drop_duplicates(['n9','n10']).sort_values('n9')
        x=d.n9+d.n10
        ax.fill_between(x,d.p2_5,d.p97_5,color=COL[2],alpha=.15,label='2.5–97.5% of pools')
        ax.plot(x,d['median'],'o-',color=COL[2],ms=3.5,label='Median')
        ax.set(xscale='log',ylim=(-1,1.05),xlabel='HEC9 + HEC10 candidate count',ylabel='Six-specimen retention Spearman ρ')
        ax.set_xticks([14,30,66,132,286],['14','30','66','132','286'])
        ax.legend(frameon=False,fontsize=7,loc='lower right')
        d.to_csv(FIG/'pool_A_plot_data.csv',index=False);style(ax,'A','Candidate-pool size')
    elif which=='B':
        d=pd.read_csv(HERE/'exact_size_matched_rho_distribution.csv')
        ax.bar(d.rho,d.frequency,width=.025,color=COL[1])
        r=.11595420713048975;ax.axvline(r,color=COL[0],ls='--',lw=1,label='Eight-metal base restriction')
        ax.set(xlim=(-1,1),ylim=(0,1),xlabel='Retention Spearman ρ',ylabel='Fraction of 8,617,287 pools')
        ax.legend(frameon=False,fontsize=6.7,loc='upper left')
        ax.text(.97,.84,'4 HEC9 + 6 HEC10 candidates',transform=ax.transAxes,ha='right',fontsize=7)
        d.to_csv(FIG/'pool_B_plot_data.csv',index=False);style(ax,'B','Exact size-matched pools')
    elif which=='C':
        d=pd.read_csv(HERE/'random_reduction_summary.csv').query("kind=='chemically_matched'").copy();d['base']=d.condition.str[-1].astype(int);d=d.sort_values('base')
        ax.errorbar(d.base-.05,d['median'],yerr=[d['median']-d.p2_5,d.p97_5-d['median']],fmt='o',ms=3.5,capsize=2,color=COL[1],label='Size-matched random pools')
        ax.plot(d.base+.05,d.chemical_rho,'s-',ms=3.5,color=COL[2],label='Chemical restriction')
        ax.set(xticks=[4,5,6,7,8],ylim=(-1,1.05),xlabel='Minimum number of eight base metals',ylabel='Retention Spearman ρ')
        ax.legend(frameon=False,fontsize=6.5,loc='lower left')
        d.to_csv(FIG/'pool_C_plot_data.csv',index=False);style(ax,'C','Chemical family and pool size')
    elif which=='D':
        d=pd.read_csv(HERE/'small_pool_discretisation.csv')
        for n,col in zip([1,2,3],COL):
            g=d[d.survivors==n];ax.plot(g['rank'],g.eta_grid_points_selecting,'o-',color=col,label=f'{n} survivor'+('s' if n>1 else ''),ms=4)
        ax.set(xlim=(.8,3.2),ylim=(0,40),xticks=[1,2,3],xlabel='Conditional EFA rank',ylabel='Selecting points on 40-point η grid')
        ax.legend(frameon=False,fontsize=7)
        d.to_csv(FIG/'pool_D_plot_data.csv',index=False);style(ax,'D','Conditional-rank discretisation')
    elif which=='E':
        d=pd.read_csv(HERE/'focus_trajectories.csv');d=d[d.condition.str.startswith('fraction_')]
        for (name,g),col in zip(d.groupby('sample',sort=False),COL):
            g=g.sort_values('n9');ax.plot(g.n9+g.n10,g.median_rank,'o-',color=col,label=name,ms=3)
        ax.set(xscale='log',ylim=(6.3,.7),yticks=range(1,7),xlabel='HEC9 + HEC10 candidate count',ylabel='Median rank among six specimens')
        ax.set_xticks([14,30,66,132,286],['14','30','66','132','286'])
        ax.legend(frameon=False,fontsize=6.4,ncol=2)
        d.to_csv(FIG/'pool_E_plot_data.csv',index=False);style(ax,'E','Individual priority trajectories')
def main():
    for letter in 'ABCDE':
        fig,ax=plt.subplots(figsize=(3.65,2.8),layout='constrained');panel(ax,letter);save(fig,letter);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(7.3,5.5),layout='constrained')
    for ax,letter in zip(axes.flat,'ABCD'):panel(ax,letter)
    save(fig,'assembled');plt.close(fig)
    g=pd.read_csv(HERE/'all_order_pool_stability.csv')
    f,axes=plt.subplots(1,2,figsize=(7.3,2.8),layout='constrained')
    for n,d in g.groupby('order'):
        ag=d.groupby('fraction').agg(rho=('rho','median'),jaccard=('jaccard','median'))
        for ax,col in zip(axes,['rho','jaccard']):ax.plot(ag.index,ag[col],marker='o',ms=3,label=f'HEC{n}')
    for ax,letter,lab in zip(axes,'AB',['Median rank Spearman ρ','Median top-10% Jaccard']):
        ax.set(xlabel='Retained candidate fraction',ylabel=lab,ylim=(-1,1.05) if letter=='A' else (0,1.05));style(ax,letter,'All-order pool stability')
    axes[1].legend(frameon=False,ncol=2,fontsize=6.5);save(f,'all_orders');plt.close(f)
    g.to_csv(FIG/'pool_all_orders_plot_data.csv',index=False)
if __name__=='__main__':main()
