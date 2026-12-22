"""Plot saved source-held-out phase results in vector and 600 dpi formats."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
H=Path(__file__).resolve().parent;O=H.parent/'figures';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white'})
methods={'basin_frozen_geometry':'Basin support','direct_GMM':'Direct GMM','logistic_train_preprocessing':'Logistic','random_forest_train_preprocessing':'Random forest','EFA':'GNN EFA','descriptor_mean':'Descriptor mean'}
colors=dict(zip(methods,plt.get_cmap('viridis')(np.linspace(.05,.87,len(methods)))))
d=pd.read_csv(H/'out_of_fold_predictions.csv').query("cohort=='characterization'")
m=pd.read_csv(H/'comparative_performance.csv').query("cohort=='characterization'")
c=pd.read_csv(H/'retained_fraction_curves.csv').query("cohort=='characterization'")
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
 elif kind=='retention':
  for key,name in methods.items():
   g=c[c.method.eq(key)];ax.plot(g.alpha,g.balanced_accuracy,label=name,color=colors[key],lw=1.25)
  ax.axvline(.3,color='.6',lw=.7,ls='--');ax.set(xlabel='Within-order retained fraction',ylabel='Balanced accuracy',xlim=(.05,.5),ylim=(0,1))
 else:
  baseline=m[m.method.eq('basin_frozen_geometry')].AUROC_priority.iloc[0]
  g=m[m.method.str.startswith('without_')].copy();g['feature']=g.method.str.replace('without_norm_','',regex=False)
  ax.barh(g.feature,g.AUROC_priority,color=plt.get_cmap('viridis')(.5),height=.6)
  ax.axvline(baseline,color=plt.get_cmap('viridis')(.05),lw=1,ls='--',label='All eight descriptors')
  ax.set(xlabel='Source-held-out priority AUROC',xlim=(0,1));ax.invert_yaxis()
 ax.spines[['top','right']].set_visible(True);ax.grid(axis='x',color='.92',lw=.5);ax.set_axisbelow(True)
fig,axes=plt.subplots(2,2,figsize=(7.2,5.1),layout='constrained')
for ax,kind,label,title in zip(axes.flat,['roc','pr','retention','ablation'],'ABCD',['Phase ranking','Precision and recall','Retained-fraction sensitivity','Descriptor ablation']):
 panel(ax,kind);ax.set_title(label+'  '+title,loc='left',weight='bold')
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='outside lower center',frameon=False,fontsize=7)
save(fig,'phase_benchmarks');plt.close(fig)
for kind in ['roc','pr','retention','ablation']:
 fig,ax=plt.subplots(figsize=(3.5,2.8),layout='constrained');panel(ax,kind)
 ax.legend(frameon=False,fontsize=6,loc='best');save(fig,'phase_'+kind);plt.close(fig)
d.to_csv(O/'phase_plot_oof_data.csv',index=False);c.to_csv(O/'phase_plot_retained_fraction_data.csv',index=False);m.to_csv(O/'phase_plot_metrics_data.csv',index=False)
