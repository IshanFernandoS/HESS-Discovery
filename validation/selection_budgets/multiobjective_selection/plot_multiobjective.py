"""Publication figures from exact multiobjective subsets and weighted pairs."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=ROOT/'11_figures'
plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})
KEYS=['Joint index','Raw EFA','EFA percentile','Geometric mean','Arithmetic mean','Minimum percentile']
COLS=dict(zip(KEYS,plt.get_cmap('viridis')(np.linspace(.06,.86,len(KEYS)))))
STYLE={'Joint index':'-','Raw EFA':'--','EFA percentile':':','Geometric mean':'-.','Arithmetic mean':'--','Minimum percentile':'-.'}
def save(fig,name):
 for ext in ['svg','pdf','png']:fig.savefig(OUT/(name+'.'+ext),dpi=600,bbox_inches='tight',pad_inches=.05)
def finish(ax):
 ax.spines[['top','right']].set_visible(True);ax.grid(color='.92',lw=.5);ax.set_axisbelow(True)
def main():
 p=pd.read_csv(H/'pareto_membership.csv');d=pd.read_csv(H/'multiobjective_budget_performance.csv');u=pd.read_csv(H/'combined_utility_sensitivity.csv')
 c='same_basis_complete';s=d[(d.cohort==c)&(d.scenario=='unrestricted')];v=u[(u.cohort==c)&(u.scenario=='unrestricted')]
 def panel(ax,kind):
  if kind=='pareto':
   a=p[p.cohort.eq(c)]
   ax.scatter(a.r_min,a.evenness,color=plt.get_cmap('viridis')(.5),s=25,zorder=3)
   fr=a[a.pareto_nondominated];ax.scatter(fr.r_min,fr.evenness,color=plt.get_cmap('viridis')(.06),marker='*',s=95,zorder=4)
   for i,rr in enumerate(a.itertuples()):
    name=rr.record_id.replace('HEC','H').replace('Wang20','W20')
    offset=(4,4) if i%2==0 else (4,-8)
    ax.annotate(name,(rr.r_min,rr.evenness),xytext=offset,textcoords='offset points',fontsize=5.8)
   ax.set(xlabel='Minimum matrix-cation retention',ylabel='Normalized effective cation number',xlim=(-.03,1),ylim=(0.86,1.015))
  elif kind in ['hypervolume','acceptance']:
   metric='hypervolume_0_0' if kind=='hypervolume' else 'any_joint_acceptable_0.5_0.975'
   a=s[s.metric.eq(metric)]
   for key in KEYS:
    z=a[a.method.eq(key)];ax.plot(z.k,z.value,label=key,color=COLS[key],ls=STYLE[key],lw=1.2)
   ref=a[a.method.eq(KEYS[0])]
   ax.plot(ref.k,ref.random_value,color='.65',ls=':',lw=1,label='Random')
   ax.plot(ref.k,ref.oracle_value,color='.25',ls='--',lw=.8,label='Oracle')
   ax.set(xlabel='Synthesis budget k',ylabel='Expected hypervolume' if kind=='hypervolume' else 'Fraction with an acceptable member',xlim=(1,9),ylim=(0,1));ax.set_xticks([1,3,5,7,9])
   if kind=='acceptance':ax.text(.04,.05,'Retention ? 0.50 and evenness ? 0.975',transform=ax.transAxes,fontsize=6.4)
  else:
   a=v[(v.method=='Joint index')&v.scaling.eq('natural')].set_index(['k','weight_retention']).expected_mean_utility
   b=v[(v.method=='Raw EFA')&v.scaling.eq('natural')].set_index(['k','weight_retention']).expected_mean_utility
   diff=(a-b).unstack('weight_retention')
   limit=max(.01,float(np.abs(diff.to_numpy()).max()))
   im=ax.imshow(diff.to_numpy(),origin='lower',aspect='auto',cmap='PuOr',vmin=-limit,vmax=limit,extent=(-.05,1.05,.5,9.5),interpolation='nearest')
   ax.set(xlabel='Retention weight w',ylabel='Synthesis budget k',xticks=[0,.5,1],yticks=[1,3,5,7,9])
   bar=ax.figure.colorbar(im,ax=ax,fraction=.046,pad=.03)
   bar.set_label('Joint minus raw EFA mean utility',fontsize=7)

  finish(ax)
 fig,axes=plt.subplots(2,2,figsize=(7.2,5.2),layout='constrained')
 for ax,kind,letter,title in zip(axes.flat,['pareto','hypervolume','acceptance','utility'],'ABCD',['Measured outcome trade-off','Hypervolume recovery','Joint experimental acceptance','Joint minus EFA utility']):panel(ax,kind);ax.set_title(letter+'  '+title,loc='left',weight='bold')
 handles,labels=axes[0,1].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='outside lower center',frameon=False,fontsize=7)
 save(fig,'fig5_multiobjective');plt.close(fig)
 for kind in ['pareto','hypervolume','acceptance','utility']:
  fig,ax=plt.subplots(figsize=(3.5,2.7),layout='constrained');panel(ax,kind);save(fig,'fig5_'+kind);plt.close(fig)
 # Pairwise figure uses exact observations and no independent-pair confidence intervals.
 d=pd.read_csv(ROOT/'05_ndcg_and_pairwise/weighted_pairwise_concordance.csv')
 focus=d[d.indifference.eq('exact_outcome')&d.method.isin(KEYS)&d.scope.eq('all')]
 fig,axes=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained')
 for ax,end,cohort,letter,title in [(axes[0],'r_min','complete_retention','A','Retention contrasts'),(axes[1],'N_eff_over_n','evenness_available','B','Evenness contrasts')]:
  gg=focus[(focus.endpoint==end)&(focus.cohort==cohort)].set_index('method').loc[KEYS]
  y=np.arange(len(KEYS))
  ax.barh(y-.16,gg.concordance,height=.27,color=plt.get_cmap('viridis')(.2),label='Equal pair weight')
  ax.barh(y+.16,gg.weighted_concordance,height=.27,color=plt.get_cmap('viridis')(.6),label='Outcome-difference weight')
  ax.set_yticks(y,KEYS);ax.invert_yaxis();ax.set(xlabel='Pairwise concordance',xlim=(0,1));ax.set_title(letter+'  '+title,loc='left',weight='bold');finish(ax)
 axes[1].legend(frameon=False,fontsize=6,loc='lower right');save(fig,'fig3_pairwise_concordance');plt.close(fig)
 p.to_csv(OUT/'fig5_pareto_plot_data.csv',index=False);s[s.method.isin(KEYS)].to_csv(OUT/'fig5_budget_plot_data.csv',index=False);v[v.method.isin(KEYS)].to_csv(OUT/'fig5_utility_plot_data.csv',index=False);focus.to_csv(OUT/'fig3_pairwise_plot_data.csv',index=False)
if __name__=='__main__':main()
