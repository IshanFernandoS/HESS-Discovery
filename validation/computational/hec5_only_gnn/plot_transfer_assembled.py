from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];D=R/'04_hec5_only_gnn'
def main():
 plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
 met=pd.read_csv(D/'search/hec6_metrics.csv');res=pd.read_csv(D/'search/hec6_residuals.csv');bench=pd.read_csv(D/'benchmark_summary.csv')
 fig=plt.figure(figsize=(7.2,5.4),layout='constrained');grid=fig.add_gridspec(2,2,height_ratios=[1.5,1])
 a=fig.add_subplot(grid[0,0]);b=fig.add_subplot(grid[0,1]);c=fig.add_subplot(grid[1,:])
 names=['deployed','HEC5-selected GNN ensemble','ridge','forest','extra_trees','boosting','mlp','svr','mean']
 g=met.set_index('model').loc[names];lab=['Deployed GNN','HEC5-selected GNN','Ridge','Random forest','Extra Trees','Gradient boosting','MLP','SVR','Mean']
 a.barh(range(len(g)),g.MAE,color=['#3b528b','#21918c']+['#aab4b8']*7);a.set_yticks(range(len(g)),lab,fontsize=7);a.invert_yaxis();a.set_xlabel('HEC6 MAE ((eV atom⁻¹)⁻¹)');a.set_title('A',loc='left',fontweight='bold')
 g.to_csv(R/'figures/transfer_A_source.csv')
 for name,col,mark in [('HEC5-selected GNN ensemble','#21918c','o'),('ridge','#3b528b','s')]:
  q=res[res.model==name];b.scatter(q.target,q.prediction,s=18,facecolor='none',edgecolor=col,marker=mark,label='GNN' if mark=='o' else 'Ridge')
 b.plot([0,100],[0,100],color='.65',lw=.7,ls='--');b.set(xlim=(0,110),ylim=(0,110),xlabel='Reference EFA',ylabel='Predicted EFA');b.set_title('B',loc='left',fontweight='bold');b.legend(frameon=False,fontsize=7)
 res.to_csv(R/'figures/transfer_B_source.csv',index=False)
 timings=bench[(bench.model=='deployed')&bench.component.isin(['full_pool_forward','full_graphs_inference_support_screen'])]
 c.barh([0,1],timings.median_seconds,color=['#3b528b','#21918c']);c.set_yticks([0,1],['Prepared-graph inference','Complete graph-to-screen workflow'],fontsize=7);c.set_xlabel('Seconds for 3,301 candidates, one CPU thread');c.set_title('C',loc='left',fontweight='bold')
 timings.to_csv(R/'figures/transfer_C_source.csv',index=False)
 for ax in [a,c]:ax.set_xlim(left=0);ax.xaxis.grid(True,color='.9');ax.set_axisbelow(True)
 b.grid(color='.92')
 for ext in ['pdf','svg','png']:fig.savefig(R/'figures'/f'transfer_assembled.{ext}',dpi=600)
 plt.close(fig)
if __name__=='__main__':main()
