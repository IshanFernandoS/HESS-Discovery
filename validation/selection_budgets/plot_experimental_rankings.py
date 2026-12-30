
"""Figure 3: measured rankings and exact early-budget inclusion."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from budget_engine import feasible,choose
R=Path(__file__).resolve().parent;F=R/'11_figures'
plt.rcParams.update({'font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in'})
def main():
 F.mkdir(parents=True,exist_ok=True)
 df=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv')
 ids=json.loads((R/'02_experimental_endpoints/cohorts.json').read_text())['B_complete_vector_retention9']
 df=df[df.record_id.isin(ids)].merge(pd.read_csv(R/'01_screening_methods/candidate_scores.csv'),on=['Composition','n_metals'],suffixes=('','_score')).sort_values('r_min',ascending=False).reset_index(drop=True)
 ms=['Joint index','Raw EFA'];colors=['#21918c','#3b528b']
 for m in ms:df[m+'_rank']=rankdata(-df[m],method='average')
 labels=df['sample'].tolist();y=np.arange(len(df))
 memberships=[]
 for m in ms:
  for k in [1,2,3]:
   selected=choose(feasible(df,k,'unrestricted'),df[m].to_numpy())
   allocations=selected.mean(axis=0)
   for i,row in df.iterrows():memberships.append({'method':m,'k':k,'sample':row['sample'],'Composition':row.Composition,'inclusion_probability':allocations[i]})
 mem=pd.DataFrame(memberships);mem.to_csv(F/'Figure3D_source.csv',index=False);df.to_csv(F/'Figure3ABC_source.csv',index=False)
 def draw(ax,i):
  ax.set_title('ABCD'[i],loc='left',fontweight='bold')
  if i<2:
   col='r_min' if i==0 else 'N_eff_over_n'
   ax.barh(y,df[col],height=.58,color=plt.cm.viridis(np.linspace(.15,.85,len(df))))
   ax.set_yticks(y,labels,fontsize=6.5);ax.invert_yaxis();ax.set_xlabel('Minimum cation retention' if i==0 else 'Normalized effective cation number')
   ax.grid(axis='x',color='.92');ax.set_axisbelow(True);ax.set_xlim(0,1.04)
  elif i==2:
   for m,c,off in zip(ms[1:],colors[1:],[0]):
    ax.scatter(df[m+'_rank']-df['Joint index_rank'],y+off,color=c,s=20,label=m+' minus joint')
   ax.axvline(0,color='.6',ls='--',lw=.8);ax.set_yticks(y,labels,fontsize=6.5);ax.invert_yaxis();ax.set_xlabel('Difference in measured-cohort priority rank');ax.grid(axis='x',color='.92');ax.legend(frameon=False,fontsize=6)
  else:
   cols=[f'{m}\nk={k}' for m in ms for k in [1,2,3]]
   vals=np.array([mem[(mem.method==m)&(mem.k==k)].inclusion_probability.to_numpy() for m in ms for k in [1,2,3]]).T
   im=ax.imshow(vals,aspect='auto',cmap='viridis',vmin=0,vmax=1)
   ax.set_xticks(range(len(cols)),cols,rotation=90,fontsize=6);ax.set_yticks(y,labels,fontsize=6.5)
   ax.set_xticks(np.arange(-.5,len(cols),1),minor=True);ax.set_yticks(np.arange(-.5,9,1),minor=True);ax.grid(which='minor',color='white',lw=.5);ax.tick_params(which='minor',length=0)
   ax.figure.colorbar(im,ax=ax,fraction=.04,pad=.02,label='Inclusion fraction')
 def save(fig,name):
  for ext in ['svg','pdf','png']:fig.savefig(F/f'{name}.{ext}',dpi=600,bbox_inches='tight')
  plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(8,7.2),layout='constrained')
 for i,ax in enumerate(axes.flat):draw(ax,i)
 save(fig,'Figure3_experimental_rankings')
 for i in range(4):
  fig,ax=plt.subplots(figsize=(4.7,3.5),layout='constrained');draw(ax,i);save(fig,'Figure3_panel'+'ABCD'[i])
 (F/'Figure3_caption.txt').write_text('Measured complete-vector cohort (N=9, two source-dependence groups). A-B: observed endpoints in decreasing retention order. C: positive values mean the comparator assigns a worse (larger) priority rank than the joint index; rank ties use midranks. D: exact inclusion fractions across uniformly resolved boundary-score ties at k=1,2,3. This heatmap describes measured-cohort selection, not measured performance across the full 3,301 candidates.')
if __name__=='__main__':main()
