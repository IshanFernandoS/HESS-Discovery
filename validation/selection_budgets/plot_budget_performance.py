from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;F=R/'11_figures'
METHODS=['Joint index','Raw EFA','EFA percentile','Minimum percentile','Random','Oracle']
COLORS=['#21918c','#3b528b','#440154','#a0b638','#aab2b5','#333333']
plt.rcParams.update({'font.size':8,'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
def main():
 F.mkdir(parents=True,exist_ok=True)
 allrows=pd.read_csv(R/'03_budget_performance/all_budget_metrics.csv')
 df=allrows[(allrows.cohort=='B_complete_vector_retention9')&(allrows.scenario=='unrestricted')]
 dep=pd.read_csv(R/'06_depletion_avoidance/depletion_metrics.csv')
 dep=dep[(dep.cohort=='B_complete_vector_retention9')&(dep.scenario=='unrestricted')&(dep.endpoint=='retention')&(dep.threshold==.25)]
 auc=pd.read_csv(R/'04_recovery_and_regret/integrated_performance.csv')
 auc=auc[(auc.cohort=='B_complete_vector_retention9')&(auc.scenario=='unrestricted')]
 def curves(ax,endpoint,metric,label):
  g=df[df.endpoint==endpoint]
  groups={}
  for method,col in zip(METHODS,COLORS):
   q=g[g.method==method].sort_values('k');key=tuple(q[metric].round(12))
   if key in groups:groups[key][0].append(method)
   else:groups[key]=([method],q,col)
  for names,q,col in groups.values():
   ax.plot(q.k,q[metric],marker='o',ms=3,lw=1.1,color=col,ls='--' if names[0] in ['Random','Oracle'] else '-',label=' / '.join(names))
  ax.set_xlabel('Synthesis budget k (measured cohort, N = 9)');ax.set_ylabel(label);ax.set_xticks(range(1,10));ax.grid(color='.92');ax.legend(frameon=False,fontsize=6.4)
  return g[g.method.isin(METHODS)]
 configs1=[('retention','mean','Mean minimum retention'),('evenness','mean','Mean normalized effective cation number'),('retention','recovery','Expected top-k retention recovery'),('retention','regret','Mean retention selection regret')]
 configs2=[('retention','NDCG','NDCG, linear retention gain'),('evenness','NDCG','NDCG, linear evenness gain')]
 def panel(figid,ix,ax):
  letter='ABCD'[ix];ax.set_title(letter,loc='left',fontweight='bold')
  if figid==1:g=curves(ax,*configs1[ix])
  elif ix<2:g=curves(ax,*configs2[ix])
  elif ix==2:
   g=dep[dep.method.isin(METHODS)]
   for method,col in zip(METHODS,COLORS):
    q=g[g.method==method];ax.plot(q.k,q.probability_any_depleted,color=col,marker='o',ms=3,label=method)
   ax.set(xlabel='Synthesis budget k',ylabel='Fraction selecting any r_min < 0.25',ylim=(-.025,1.025));ax.set_xticks(range(1,10));ax.grid(color='.92');ax.legend(frameon=False,fontsize=6)
  else:
   g=auc[auc.method.isin(METHODS)]
   for off,(endpoint,col) in enumerate([('retention','#3b528b'),('evenness','#21918c')]):
    q=g[g.endpoint==endpoint].set_index('method').loc[METHODS]
    ax.barh(np.arange(len(q))+(off-.5)*.34,q.normalized_excess_AUC,height=.3,color=col,label=endpoint)
   ax.set_yticks(range(len(METHODS)),METHODS,fontsize=6.7);ax.invert_yaxis();ax.set_xlabel('Integrated excess performance (random = 0, oracle = 1)');ax.axvline(0,color='.6',lw=.7);ax.legend(frameon=False,fontsize=7)
  g.to_csv(F/f'Figure{figid}{letter}_source.csv',index=False)
 def save(fig,name):
  for ext in ['svg','pdf','png']:fig.savefig(F/f'{name}.{ext}',dpi=600,bbox_inches='tight')
  plt.close(fig)
 for fid in [1,2]:
  fig,axes=plt.subplots(2,2,figsize=(7.2,5.4),layout='constrained')
  for ix,ax in enumerate(axes.flat):panel(fid,ix,ax)
  save(fig,f'Figure{fid}_assembled')
  for ix in range(4):
   fig,ax=plt.subplots(figsize=(4.1,3.1),layout='constrained');panel(fid,ix,ax);save(fig,f'Figure{fid}_panel'+ 'ABCD'[ix])
 (F/'Figure1_2_captions.txt').write_text('Figures1–2 use the same nine complete-vector observations for both endpoints. Scores remain referenced to the complete original candidate universe. Every boundary tie is enumerated uniformly. Nonlinear statistics are expectations across actual selected sets. Oracle and random selection follow the same constraints. Recovery averages intersection with uniformly tie-resolved optimal sets. NDCG uses linear gains; near-unity evenness scores reflect its narrow numerical range. The depletion criterion r_min<0.25 is exploratory. AUC uses trapezoidal integration over k/N from1/Nto1, divided by this interval length. Grouped legend names identify identical numerical curves.')
if __name__=='__main__':main()
