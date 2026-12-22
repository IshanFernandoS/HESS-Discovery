"""Native publication plots, without invented uncertainty intervals."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H=Path(__file__).resolve().parent
D=pd.read_csv(H/'condition_endpoints_and_ratios.csv')
plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.labelsize':8,
 'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.7,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
C=plt.get_cmap('viridis');teal=C(.53);purple=C(.13);grey='.6'

def draw(ax,key):
    guo=D[D.series.eq('Guo2023')];qin=D[D.series.eq('Qin2022')]
    if key in ['A','B']:g=guo;labels=['As-prepared','2000 C,1 h','2100 C,1 h','2000 C,6 h','2100 C,6 h']
    else:g=qin;labels=['Direct','Direct+5C','Preheat','Preheat+5C']
    x=np.arange(len(g))
    if key in ['A','C']:
        ax.plot(x,g.r_min,'o-',color=teal,ms=4,lw=1.2,label='Minimum cation ratio')
        ax.plot(x,g.N_eff_over_n,'s--',color=purple,mfc='white',ms=4,lw=1.0,label='Effective cation number / n')
        ax.axhline(1,color='.65',lw=.7,ls=':')
        ax.set_ylabel('Intended-cation endpoint')
        ax.set_ylim((.67,1.025) if key=='A' else (.1,1.04))
        ax.text(.03,.05,'One chemistry; frozen I = %.3f'%g['Joint index'].iloc[0],transform=ax.transAxes,fontsize=7)
        if key=='A':ax.legend(frameon=False,fontsize=6.5,loc='center right')
        else:ax.legend(frameon=False,fontsize=6.5,loc='center left',bbox_to_anchor=(.02,.45))
    elif key=='B':
        ax.plot(x,g.bulk_porosity_percent,'o-',color=purple,ms=4,lw=1.2,label='Bulk porosity (Archimedes)')
        ax.plot(x,g.oxide_EBSD_area_percent,'s--',color=teal,ms=4,lw=1,label='Oxide area fraction (EBSD)')
        ax.set_ylabel('Reported fraction (%)');ax.set_ylim(-.4,10.2)
        ax.legend(frameon=False,fontsize=6.5,loc='upper left')
    else:
        ax.plot(x,g.ratio_Cr,'o-',color=purple,ms=4,lw=1.2,label='Cr ratio')
        ax.plot(x,g.ratio_Hf,'s--',color=teal,mfc='white',ms=4,lw=1.0,label='Hf ratio')
        ax.axhline(1,color='.65',ls=':',lw=.7)
        ax.set_ylim(.08,1.22);ax.set_ylabel('Intended-cation ratio')
        ax.legend(frameon=False,fontsize=6.5,loc='lower left')
    titles={'A':'Matrix response to annealing','B':'Purification and porosity differ',
            'C':'Specimen response to heat and carbon','D':'The limiting cation changes'}
    ax.set_title(key+'  '+titles[key],loc='left',weight='bold')
    ax.set_xticks(x,labels,rotation=24,ha='right')
    ax.set_xlim(-.35,len(g)-.65)
    ax.grid(axis='y',color='.91',lw=.5);ax.set_axisbelow(True)
    ax.tick_params(direction='in',top=True,right=True,width=.7,length=3)
    for sp in ax.spines.values():sp.set_visible(True);sp.set_color('.35')

def save(fig,path):
    for ext in ['pdf','svg','png']:fig.savefig(str(path)+'.'+ext,dpi=600,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)

def main():
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.7),layout='constrained')
    for ax,key in zip(axes.flat,'ABCD'):draw(ax,key)
    save(fig,H/'within_chemistry_processing_4panels')
    for key in 'ABCD':
        fig,ax=plt.subplots(figsize=(3.6,2.85),layout='constrained');draw(ax,key)
        save(fig,H/('within_chemistry_'+key))
    D.to_csv(H/'within_chemistry_plot_source.csv',index=False)

if __name__=='__main__':main()
