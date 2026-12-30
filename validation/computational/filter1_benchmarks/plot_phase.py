"""Plot saved source-held-out phase results in vector and 600 dpi formats."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
H=Path(__file__).resolve().parent;O=H.parent/'figures';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white'})
methods={'basin_frozen_geometry':'Basin support','direct_GMM':'Direct GMM'}
colors=dict(zip(methods,plt.get_cmap('viridis')(np.linspace(.05,.87,len(methods)))))
d=pd.read_csv(H/'out_of_fold_predictions.csv').query("cohort=='characterization'")
m=pd.read_csv(H/'comparative_performance.csv').query("cohort=='characterization'")
def save(fig,name):
 for ext in ['svg','pdf','png']:fig.savefig(O/(name+'.'+ext),dpi=600,bbox_inches='tight',pad_inches=.05)
def panel(ax,kind):
 if kind in ['roc','pr']:
  for key,name in methods.items():
   g=d[d.method.eq(key)]
   if kind=='roc':x,y,_=roc_curve(g.phase_target,1-g.q,sample_weight=g.weight)
   else:y,x,_=precision_recall_curve(g.phase_target,1-g.q,sample_weight=g.weight)
   ax.plot(x,y,label=name,color=colors[key],lw=1.25)
  ax.set(xlim=(0,1),ylim=(0,1),xlabel='False positive rate' if kind=='roc' else 'Recall',ylabel='True positive rate' if kind=='roc' else 'Precision')
  if kind=='roc':ax.plot([0,1],[0,1],color='.7',lw=.7,ls='--')
 ax.spines[['top','right']].set_visible(True);ax.grid(axis='x',color='.92',lw=.5);ax.set_axisbelow(True)
fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),layout='constrained')
for ax,kind,label,title in zip(axes.flat,['roc','pr'],'AB',['Phase ranking','Precision and recall']):
 panel(ax,kind);ax.set_title(label+'  '+title,loc='left',weight='bold')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='outside lower center',frameon=False,fontsize=7)
save(fig,'phase_benchmarks');plt.close(fig)
for kind in ['roc','pr']:
 fig,ax=plt.subplots(figsize=(3.5,2.8),layout='constrained');panel(ax,kind)
 ax.legend(frameon=False,fontsize=6,loc='best');save(fig,'phase_'+kind);plt.close(fig)
d.to_csv(O/'phase_plot_oof_data.csv',index=False);m.to_csv(O/'phase_plot_metrics_data.csv',index=False)
