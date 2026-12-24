
"""Measured-cohort budget comparison; no refitting or outcome-defined priorities."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent; F=R/'13_figures'
METHODS=['Joint index','WSM','WPM','TOPSIS fixed','VIKOR','Chebyshev','Pareto percentile','Random','Oracle']
plt.rcParams.update({'font.size':8,'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
def main():
 d=pd.read_csv(R/'04_budget_performance/scalar_results/03_budget_performance/all_budget_metrics.csv')
 d=d[(d.cohort=='B_complete_vector_retention9')&(d.scenario=='unrestricted')&d.method.isin(METHODS)]
 colors=dict(zip(METHODS,plt.cm.viridis(np.linspace(.05,.88,len(METHODS)))))
 colors.update({'Random':'.65','Oracle':'.2'})
 def panel(ax,idx):
  end,metric,label=[('retention','mean','Mean minimum cation retention'),('evenness','mean','Mean normalized effective cation number'),('retention','recovery','Expected top-k retention recovery'),('retention','regret','Mean retention regret')][idx]
  q=d[d.endpoint==end];groups={}
  for m in METHODS:
   z=q[q.method==m].sort_values('k');key=tuple(z[metric].round(12))
   if key in groups:groups[key][0].append(m)
   else:groups[key]=([m],z)
  for names,z in groups.values():
   m=names[0];ax.plot(z.k,z[metric],color=colors[m],lw=1.25,marker='o',ms=3,ls='--' if m in ['Random','Oracle'] else '-',label=' / '.join(names))
  ax.set(xlabel='Synthesis budget k (N = 9 measured observations)',ylabel=label,xticks=range(1,10))
  ax.set_title('ABCD'[idx],loc='left',fontweight='bold');ax.grid(color='.93');ax.legend(frameon=False,fontsize=6.1)
  q.to_csv(F/f'FigureM2{"ABCD"[idx]}_source.csv',index=False)
 def save(fig,name):
  for ext in ['png','svg','pdf']:fig.savefig(F/f'{name}.{ext}',dpi=600,bbox_inches='tight')
  plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(7.5,5.6),layout='constrained')
 for i,ax in enumerate(axes.flat):panel(ax,i)
 save(fig,'FigureM2_experimental_budgets')
 for i in range(4):
  fig,ax=plt.subplots(figsize=(4.2,3.2),layout='constrained');panel(ax,i);save(fig,f'FigureM2_panel{"ABCD"[i]}')
 (F/'FigureM2_caption.txt').write_text('Measured-cohort MCDM comparison using nine complete matrix-cation vectors from two source-dependence groups. Original full-universe within-order criteria, equal weights and default method conventions are retained. Curves show exact expectations over boundary ties. Oracle selection maximizes the measured endpoint under the same unrestricted budget; no unmeasured candidate is assigned an experimental outcome. Identical curves share a legend entry. This is a retrospective descriptive comparison, not a prospective independent validation.')
if __name__=='__main__':main()
