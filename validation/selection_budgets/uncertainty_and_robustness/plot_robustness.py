"""Figure 4, outcome-based robustness under exact experimental synthesis budgets."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'08_uncertainty_and_robustness';F=ROOT/'11_figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','xtick.direction':'in','ytick.direction':'in'})
COL={'Joint index':'#21918c','Raw EFA':'#440154','Geometric mean':'#31688e','Minimum percentile':'#75ad38'}
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/(name+'.'+ext),dpi=600,bbox_inches='tight',facecolor='white')
def panel(ax,letter):
 d=pd.read_csv(O/'fixed_score_sensitivity_performance.csv')
 if letter=='A':
  g=d.query("cohort=='Y_free_complete_6' and endpoint=='r_min' and sensitivity=='original'")
  for method,col in COL.items():
   z=g[g.method==method];ax.plot(z.k,z['mean'],marker={'Joint index':'o','Raw EFA':'s','Geometric mean':'^','Minimum percentile':'d'}[method],ms=3.5,color=col,label=method)
  ax.set(xlabel='Synthesis budget k (six Y-free observations)',ylabel='Mean minimum cation retention',ylim=(0,1))
  ax.legend(frameon=False,fontsize=6.5);title='Y-free complete vectors'
 elif letter=='B':
  g=d.query("cohort.str.startswith('complete_order_') and endpoint=='r_min' and sensitivity=='original' and k==2",engine='python').copy()
  g['order']=g.cohort.str.split('_').str[-1].astype(int)
  for j,(method,col) in enumerate(COL.items()):
   z=g[g.method==method].sort_values('order');ax.plot(z.order+(j-1.5)*.04,z['mean'],marker=['o','s','^','d'][j],ls='none',ms=4,color=col,label=method)
  ax.set(xticks=[8,9,10],xticklabels=['HEC8','HEC9','HEC10'],ylabel='Mean retention at k = 2 of 3',ylim=(0,1));title='Within-order selection'
  ax.text(.97,.97,'Horizontal offsets show overlapping methods',transform=ax.transAxes,ha='right',va='top',fontsize=6)
 elif letter=='C':
  g=pd.read_csv(O/'near_background_ordinal_ties.csv').query("cohort=='complete_vector_9'")
  for method in ['Joint index','Raw EFA']:
   z=g[g.method==method];col=COL[method]
   ax.plot(z.k,z.numeric_optimal_probability,'o-',ms=3,color=col,label=method+' numerical')
   ax.plot(z.k,z.Y_tied_ordinal_optimal_probability,'--',lw=1.1,color=col,label=method+' Y tied')
  ax.set(xlabel='Synthesis budget k (nine observations)',ylabel='Optimal shortlist recovery',ylim=(-.03,1.03));title='Near-background Y rank ties'
  ax.legend(frameon=False,fontsize=6)
 else:
  g=pd.read_csv(ROOT/'10_statistical_comparisons/omission_sensitivity_ranges.csv').query("cohort=='complete_vector_9' and endpoint=='r_min' and sensitivity=='leave_chemistry_out'")
  for method in ['Raw EFA','Geometric mean']:
   z=g[g.comparator==method].sort_values('k');col=COL[method]
   ax.plot(z.k,z.mean_delta,marker='o',ms=3,color=col,label='Joint − '+method)
   ax.fill_between(z.k,z.minimum_delta,z.maximum_delta,color=col,alpha=.12)
  ax.axhline(0,color='.5',lw=.8,ls='--');ax.set(xlabel='Synthesis budget k after omission',ylabel='Mean-retention difference',ylim=(-.5,.5));title='Leave-one-chemistry-out sensitivity'
  ax.legend(frameon=False,fontsize=6.5)
 g.to_csv(F/f'budget_figure4_{letter}_data.csv',index=False)
 ax.set_title(title,loc='left',pad=9);ax.text(-.14,1.04,letter,transform=ax.transAxes,fontweight='bold',fontsize=11)
 ax.grid(axis='y',color='.9',lw=.5);ax.set_axisbelow(True);ax.tick_params(top=True,right=True)
def main():
 F.mkdir(exist_ok=True)
 for letter in 'ABCD':
  fig,ax=plt.subplots(figsize=(3.6,2.7),layout='constrained');panel(ax,letter);save(fig,'budget_figure4_'+letter);plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(7.3,5.5),layout='constrained')
 for ax,letter in zip(axes.flat,'ABCD'):panel(ax,letter)
 save(fig,'budget_figure4_robustness');plt.close(fig)
if __name__=='__main__':main()
