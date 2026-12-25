"""Figure M4, descriptive outcomes under paired fixed-checkpoint EFA dropout."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[1];O=BASE/'06_uncertainty_propagation';F=BASE/'13_figures'
METHODS={'Joint index':('#21918c','o'),'TOPSIS vector':('#440154','s'),'WSM':('#31688e','^'),'WPM':('#75ad38','d'),'Raw EFA':('#737d81','x'),'HV greedy':('#bca83b','P')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','xtick.direction':'in','ytick.direction':'in'})
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/(name+'.'+ext),dpi=600,bbox_inches='tight',facecolor='white')
def panel(ax,letter):
 d=pd.concat([pd.read_csv(O/'mcdm_uncertainty_budget_performance.csv'),pd.read_csv(O/'direct_HV_budget_performance.csv')],ignore_index=True)
 endpoint='N_eff_over_n' if letter=='B' else 'r_min'
 g=d[d.source.eq('EFA_only_equal_weights')&d.cohort.eq('complete_vector_9')&d.endpoint.eq(endpoint)&d.method.isin(METHODS)]
 field={'A':'expected_mean','B':'expected_mean','C':'optimal_shortlist_probability','D':'CVaR95'}[letter]
 for method,(col,marker) in METHODS.items():
  z=g[g.method==method].sort_values('k');ax.plot(z.k,z[field],color=col,marker=marker,ms=3.3,lw=1.0,label=method)
 ax.set(xlabel='Synthesis budget k (nine complete vectors)',xticks=[1,3,5,7,9],ylim=(-.025,1.025))
 ax.set_ylabel({'A':'Expected mean minimum retention','B':'Expected mean normalized evenness','C':'Retention-optimal shortlist frequency','D':'Upper-tail retention regret (CVaR95)'}[letter])
 ax.set_title({'A':'Retention under EFA uncertainty','B':'Evenness under EFA uncertainty','C':'Optimal shortlist recovery','D':'Worst-five-percent regret'}[letter],loc='left',pad=9)
 ax.text(-.14,1.04,letter,transform=ax.transAxes,fontweight='bold',fontsize=11)
 ax.grid(axis='y',color='.9',lw=.5);ax.set_axisbelow(True);ax.tick_params(top=True,right=True)
 g.to_csv(F/f'M4_{letter}_plot_data.csv',index=False)
 if letter=='A':ax.legend(frameon=False,ncol=2,fontsize=6.5,loc='lower left')
def main():
 F.mkdir(exist_ok=True)
 for letter in 'ABCD':
  fig,ax=plt.subplots(figsize=(3.6,2.7),layout='constrained');panel(ax,letter);save(fig,'M4_'+letter);plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(7.3,5.5),layout='constrained')
 for ax,letter in zip(axes.flat,'ABCD'):panel(ax,letter)
 save(fig,'M4_uncertainty');plt.close(fig)
if __name__=='__main__':main()
