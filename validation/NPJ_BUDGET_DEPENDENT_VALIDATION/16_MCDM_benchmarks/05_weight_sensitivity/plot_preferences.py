"""Preference and competitor sensitivity figures from saved computations."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;ROOT=H.parent;O=ROOT/'13_figures'
plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white'})
METHODS=['WSM','WPM','TOPSIS_fixed','TOPSIS_vector','VIKOR','Chebyshev']
COL=dict(zip(METHODS,plt.get_cmap('viridis')(np.linspace(.05,.87,len(METHODS)))))
NAME={'WSM':'Weighted sum','WPM':'Weighted product','TOPSIS_fixed':'Fixed-ideal TOPSIS','TOPSIS_vector':'Vector TOPSIS','VIKOR':'VIKOR','Chebyshev':'Chebyshev','Joint index':'Joint index'}

def save(fig,name):
 for ext in ['svg','pdf','png']:fig.savefig(O/(name+'.'+ext),dpi=600,bbox_inches='tight',pad_inches=.05)
def finish(ax):ax.grid(axis='both',color='.92',lw=.5);ax.set_axisbelow(True)

def main():
 grid=pd.read_csv(H/'weight_budget_performance.csv');design=pd.read_csv(H/'threshold_preference_budget_performance.csv');pref=pd.read_csv(ROOT/'07_preference_robustness/experimental_preference_performance.csv');exact=pd.read_csv(ROOT/'07_preference_robustness/measured_WSM_exact_rank_acceptability.csv')
 def panel(ax,kind):
  if kind in ['retention','evenness']:
   for key in METHODS:
    z=grid[(grid.method==key)&grid.endpoint.eq(kind)&grid.k.eq(2)]
    ax.plot(z.weight_basin,z.expected_regret,color=COL[key],lw=1.1,label=NAME[key])
   d=design[(design.endpoint==kind)&design.k.eq(2)];orig=d[(d.alpha_low==.05)&(d.alpha_high==.5)&(d.eta_low==.05)&(d.eta_high==.5)&d.profile.eq('uniform')&~d.reversed&d.conditional].expected_regret.iloc[0]
   ax.axhspan(d.expected_regret.min(),d.expected_regret.max(),color='.75',alpha=.22,label='Joint design range')
   ax.axhline(orig,color='.2',ls='--',lw=.8,label='Original joint')
   ax.set(xlabel='Basin objective weight',ylabel='Mean '+kind+' regret (k=2)',xlim=(0,1));ax.set_ylim(bottom=0)
  elif kind=='preference':
   for key in ['WSM','WPM','TOPSIS_fixed','Chebyshev','Epsilon_B','Original joint index']:
    z=pref[pref.distribution.eq('Uniform')&pref.endpoint.eq('retention')&pref.method.eq(key)]
    col=COL.get(key,'.35' if key=='Epsilon_B' else '.15');ax.plot(z.k,z.expected_regret,color=col,lw=1.15,ls='--' if key=='Original joint index' else (':' if key=='Epsilon_B' else '-'),label=NAME.get(key,key))
   jj=design[design.endpoint.eq('retention')].groupby('k').expected_regret.agg(['mean','min','max'])
   ax.fill_between(jj.index,jj['min'],jj['max'],color='.7',alpha=.16)
   ax.plot(jj.index,jj['mean'],color='.45',ls=':',lw=.9,label='Joint design average')
   ax.set(xlabel='Synthesis budget k',ylabel='Mean retention regret',xlim=(1,9),xticks=[1,3,5,7,9]);ax.set_ylim(bottom=0)
  else:
   z=exact[exact['rank'].eq(1)].pivot(index='Composition',columns='distribution',values='exact_rank_probability')
   z=z.loc[z.max(1)>1e-10,['Uniform','Beta_2_2','Beta_5_5','Beta_5_2','Beta_2_5']]
   im=ax.imshow(z.to_numpy(),aspect='auto',vmin=0,vmax=1,cmap='viridis');ax.set_xticks(np.arange(5),['Uniform','B(2,2)','B(5,5)','B(5,2)','B(2,5)'],rotation=25,ha='right');idmap=pd.read_csv(ROOT.parent/'02_experimental_endpoints/master_observations.csv').set_index('Composition').record_id.to_dict();ax.set_yticks(np.arange(len(z)),[idmap.get(c,c) for c in z.index],fontsize=7);ax.set_xlabel('Basin-weight distribution');ax.figure.colorbar(im,ax=ax,label='Exact first-rank acceptability',fraction=.045,pad=.03)
  finish(ax)
 fig,axes=plt.subplots(2,2,figsize=(7.3,5.2),layout='constrained')
 for ax,kind,label,title in zip(axes.flat,['retention','evenness','preference','first'],'ABCD',['Retention weight sensitivity','Evenness weight sensitivity','Uniform-preference budgets','Measured-cohort WSM acceptability']):panel(ax,kind);ax.set_title(label+'  '+title,loc='left',weight='bold')
 handles,labels=axes[0,0].get_legend_handles_labels();from matplotlib.lines import Line2D
 handles.extend([Line2D([0],[0],color='.35',ls=':'),Line2D([0],[0],color='.45',ls=':')]);labels.extend(['Epsilon ranking variant','Joint design average']);fig.legend(handles,labels,ncol=4,loc='outside lower center',frameon=False,fontsize=6.8);save(fig,'figM3_preference_sensitivity');plt.close(fig)
 for kind in ['retention','evenness','preference','first']:
  fig,ax=plt.subplots(figsize=(3.5,2.8),layout='constrained');panel(ax,kind);save(fig,'figM3_'+kind);plt.close(fig)
 grid.to_csv(O/'figM3_weight_data.csv',index=False);design.to_csv(O/'figM3_joint_design_data.csv',index=False);exact.to_csv(O/'figM3_exact_rank_data.csv',index=False)
 pool=ROOT/'08_candidate_pool_sensitivity';st=pd.read_csv(pool/'deletion_rank_summary.csv');back=pd.read_csv(pool/'backbone_six_specimen_comparison.csv');bu=pd.read_csv(pool/'deletion_experimental_draws.csv.gz');norm=pd.read_csv(pool/'normalization_rank_cases.csv')
 keys=['WSM','WPM','TOPSIS_fixed','TOPSIS_vector','Chebyshev','Joint index']
 budget_data=bu[bu.k.eq(2)&bu.endpoint.eq('r_min')&bu.method.isin(keys)].groupby(['method','fraction']).mean_regret.agg(['median','min','max']).reset_index()
 norm_data=norm[norm.condition.eq('HEC8_backbone')&norm.order.eq(9)&norm.method.isin(keys)].copy()
 def poolpanel(ax,kind):
  if kind in [9,10]:
   for key in keys:
    z=st[st.order.eq(kind)&st.method.eq(key)].sort_values('fraction')
    ax.plot(z.fraction,z.median_Jaccard,color=COL.get(key,'.15'),lw=1.1,ls='--' if key=='Joint index' else '-',label=NAME[key])
   ax.set(xlabel='Fraction of candidates retained',ylabel='Median top-10% Jaccard',xlim=(.25,.9),ylim=(0,1))
  elif kind=='backbone':
   z=back.set_index('method').loc[keys];y=np.arange(len(z));ax.barh(y-.15,z.original_rho,height=.27,color=plt.get_cmap('viridis')(.2),label='Original pool');ax.barh(y+.15,z.rho,height=.27,color=plt.get_cmap('viridis')(.65),label='Shared-base pool');ax.set_yticks(y,[NAME.get(x,x) for x in z.index]);ax.invert_yaxis();ax.set(xlabel='Six-specimen retention Spearman rho',xlim=(-1,1));ax.legend(frameon=False,fontsize=6)
  elif kind=='normalization':
   conventions=['frozen_percentile','local_percentile','within_order_minmax','global_minmax']
   matrix=norm_data.pivot(index='method',columns='normalization',values='retained_rank_rho').loc[keys,conventions]
   im=ax.imshow(matrix.to_numpy(),cmap='viridis',vmin=0,vmax=1,aspect='auto')
   ax.set_xticks(np.arange(4),['Frozen\npercentile','Local\npercentile','Within-order\nmin-max','Global\nmin-max'])
   ax.set_yticks(np.arange(len(keys)),[NAME[key] for key in keys]);ax.tick_params(axis='both',length=0)
   for i in range(len(keys)):
    for j in range(4):ax.text(j,i,f'{matrix.iloc[i,j]:.2f}',ha='center',va='center',fontsize=6.5,color='white' if matrix.iloc[i,j]<.5 else '.12')
   ax.set_xlabel('HEC9 shared-base restriction (n=4)')
   ax.figure.colorbar(im,ax=ax,fraction=.045,pad=.025,label='Rank rho versus full pool')
   return
  else:
   for key in keys:
    q=budget_data[budget_data.method.eq(key)].sort_values('fraction')
    ax.plot(q.fraction,q['median'],color=COL.get(key,'.15'),lw=1.1,ls='--' if key=='Joint index' else '-',label=NAME[key])
   ax.set(xlabel='Fraction of candidates retained',ylabel='Median regret: oracle - selected (k=2)',xlim=(.25,.9));ax.set_ylim(bottom=0)
  finish(ax)
 fig,axes=plt.subplots(2,2,figsize=(7.3,5.2),layout='constrained')
 kinds=['budget',9,'backbone','normalization'];titles=['Experimental pool-size sensitivity','Selection stability: HEC9','Shared-base restriction','Normalization and rank changes']
 for ax,kind,label,title in zip(axes.flat,kinds,'ABCD',titles):poolpanel(ax,kind);ax.set_title(label+'  '+title,loc='left',weight='bold')
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='outside lower center',frameon=False,fontsize=7);save(fig,'figM7_pool_sensitivity');plt.close(fig)
 for kind,label in zip(kinds,['A_pool_performance','B_selection_stability','C_backbone','D_normalization']):
  fig,ax=plt.subplots(figsize=(3.5,2.8),layout='constrained');poolpanel(ax,kind);save(fig,'figM7_'+label);save(fig,'figM7_'+str(kind));plt.close(fig)
 st.to_csv(O/'figM7_deletion_data.csv',index=False);back.to_csv(O/'figM7_backbone_data.csv',index=False)
 budget_data.to_csv(O/'figM7_A_pool_performance_data.csv',index=False)
 st[st.order.eq(9)&st.method.isin(keys)].to_csv(O/'figM7_B_selection_stability_data.csv',index=False)
 back[back.method.isin(keys)].to_csv(O/'figM7_C_backbone_data.csv',index=False)
 norm_data.to_csv(O/'figM7_D_normalization_data.csv',index=False)
if __name__=='__main__':main()
