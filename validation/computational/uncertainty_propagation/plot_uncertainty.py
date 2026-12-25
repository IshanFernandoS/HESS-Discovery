"""Draw complete-pool stability, reference calibration and selected-composition intervals."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];D=R/'06_uncertainty_propagation';F=R/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
def save(fig,name):
 for ext in ['svg','pdf','png']:fig.savefig(F/f'{name}.{ext}',dpi=600,bbox_inches='tight')
 plt.close(fig)
def main():
 s=pd.read_csv(D/'method_selection_stability.csv')
 c=pd.read_csv(D/'uncertainty_error_records.csv');u=pd.read_csv(D/'composition_uncertainty.csv')
 def panelA(ax):
  g=s[(s.fraction==.1)&s.order.isin([9,10])]
  methods=['EFA','own_EFA','matched_EFA','joint','reverse','intersection','arithmetic','geometric','minimum']
  for order,col,off in [(9,'#3b528b',-.18),(10,'#21918c',.18)]:
   z=g[g.order==order].set_index('method').loc[methods]
   ax.barh(np.arange(len(z))+off,z.median_fractional_Jaccard,height=.32,color=col,label=f'HEC{order}')
  ax.set_yticks(np.arange(len(methods)),methods,fontsize=7);ax.invert_yaxis();ax.set_xlim(0,1)
  ax.set_xlabel('Median fractional Jaccard with deterministic top 10%')
  ax.legend(frameon=False,ncol=2,fontsize=7);ax.xaxis.grid(True,color='.9');ax.set_axisbelow(True)
  g.to_csv(F/'uncertainty_A_source.csv',index=False)
 def panelB(ax):
  for cohort,col,mark in [('HEC5 holdout','#3b528b','o'),('HEC6','#21918c','s')]:
   z=c[c.cohort==cohort];ax.scatter(z.dropout_sd,z.absolute_error,s=18,marker=mark,facecolors='none',edgecolors=col,label=f'{cohort} (n={len(z)})')
  ax.set_xlabel('MC-dropout EFA standard deviation');ax.set_ylabel('Absolute deployed EFA error')
  ax.legend(frameon=False,fontsize=7);ax.grid(color='.92')
  c.to_csv(F/'uncertainty_B_source.csv',index=False)
 def panelC(ax):
  rec=pd.read_csv(R/'reproducibility/source_data/Supplementary_Data_1/screening/retention_records.csv').drop_duplicates('Composition')
  z=u[u.method=='joint'].set_index('Composition').loc[rec.Composition]
  y=np.arange(len(z));ax.hlines(y,z.p05,z.p95,color='#21918c',lw=1.5)
  ax.scatter(z['median'],y,s=18,c='#3b528b',zorder=3)
  ax.set_yticks(y,rec['sample'].tolist(),fontsize=6.7);ax.invert_yaxis()
  ax.set_xlabel('Joint index, median and empirical 5th–95th range')
  ax.grid(axis='x',color='.9');z.to_csv(F/'uncertainty_C_source.csv')
 fig,axes=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained');panelA(axes[0]);panelB(axes[1])
 for a,l in zip(axes,'AB'):a.set_title(l,loc='left',fontweight='bold')
 save(fig,'uncertainty_assembled')
 for name,fn in [('A',panelA),('B',panelB),('C',panelC)]:
  fig,ax=plt.subplots(figsize=(4.3,3.0),layout='constrained');fn(ax);ax.set_title(name,loc='left',fontweight='bold');save(fig,'uncertainty_'+name)
 (D/'figure_captions.txt').write_text('A. Matched-budget top10% stability across5000complete-pool MC-dropout draws. Ties at a budget boundary receive fractional allocation. Bars give medians of fractional Jaccard overlap with each method\'s deterministic priorities. B. Dropout standard deviation against absolute EFA error on55HEC5holdout and22HEC6reference compositions. HEC6influenced original checkpoint selection. C. Median and empirical5th–95thjoint-index ranges for all distinct retention chemistries. All new dropout streams use the same fixed trained checkpoint. Intervals describe sampling variation under this computational model.')
if __name__=='__main__':main()
