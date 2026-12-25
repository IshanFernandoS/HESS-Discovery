"""M1, M5 and M6 from frozen inputs and machine-readable analysis outputs."""
from pathlib import Path
from itertools import combinations
import sys,json,math
import numpy as np,pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
M=Path(__file__).resolve().parents[1];R=M.parent;F=M/'13_figures'
COLORS=plt.colormaps['viridis'](np.linspace(.06,.90,7));TEAL=plt.colormaps['viridis'](.53);PURPLE=plt.colormaps['viridis'](.1);YELLOW=plt.colormaps['viridis'](.91)
METHODS=['Joint index','Raw EFA','WSM','WPM','TOPSIS vector','TOPSIS fixed','VIKOR','Chebyshev','Compromise L2','Pareto depth','Pareto crowding','Pareto ideal','Reversed sequence','Simultaneous intersection']
LABELS={'Joint index':'Joint index','Raw EFA':'EFA','TOPSIS vector':'TOPSIS vector','TOPSIS fixed':'TOPSIS fixed','Compromise L2':'Compromise L2','Reversed sequence':'Reversed sequence','Simultaneous intersection':'Independent intersection'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'axes.linewidth':.65,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'svg.fonttype':'none','pdf.fonttype':42,'axes.axisbelow':True,'grid.color':'#e8edf0','grid.linewidth':.45})
def axes_style(ax):ax.grid(True);ax.set_xlim(-.025,1.025);ax.set_ylim(-.025,1.025)
def save(fig,name,axes=None):
 fig.savefig(F/(name+'.svg'),bbox_inches='tight');fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=600,bbox_inches='tight')
 if axes is not None:
  fig.canvas.draw();renderer=fig.canvas.get_renderer()
  for letter,ax in zip('ABCD',axes):
   box=ax.get_tightbbox(renderer).expanded(1.035,1.09).transformed(fig.dpi_scale_trans.inverted())
   for ext in ['svg','pdf','png']:fig.savefig(F/(name+'_panel'+letter+'.'+ext),bbox_inches=box,dpi=600)
 plt.close(fig)
def weights(v,k):
 v=np.round(v,8);a=rankdata(-v,method='min')-1;t=rankdata(-v,method='max')-a
 return np.clip((k-a)/t,0,1)
def m1(s,p,master):
 fig,aa=plt.subplots(2,2,figsize=(8.6,7.1),layout='constrained');aa=aa.ravel();source=[]
 for n,g in p.groupby('n_metals'):
  aa[0].scatter(g.p_B,g.p_E,s=6,color=COLORS[int(n)-5],alpha=.35,linewidths=0,label='HEC'+str(n));source.extend([dict(panel='A',**z) for z in g.to_dict('records')])
 axes_style(aa[0]);aa[0].set_title('A  Frozen objective distribution (3,301 candidates)',loc='left',fontweight='bold');aa[0].legend(ncol=2,fontsize=6,frameon=False,loc='lower left')
 for ax,n,letter in [(aa[1],9,'B'),(aa[2],10,'C')]:
  g=p[p.n_metals==n];first=g[g.front==1].sort_values('p_B');ax.scatter(g.p_B,g.p_E,s=8,c='#cdd4d8',alpha=.65,linewidths=0);ax.plot(first.p_B,first.p_E,'o-',color=PURPLE,markersize=4,linewidth=.9)
  ax.text(.025,.97,f'{len(first)}/{len(g)} on first front',va='top',transform=ax.transAxes,fontsize=7);axes_style(ax);ax.set_title(f'{letter}  HEC{n} Pareto front',loc='left',fontweight='bold');source.extend([dict(panel=letter,**z) for z in g.to_dict('records')])
 # Shortlists are drawn from each full cation-order pool, then observed locations are overlaid.
 ax=aa[3]
 for n in [9,10]:
  g=s[s.n_metals==n];k=math.ceil(.1*len(g));x=g[['Basin percentile','EFA percentile']].to_numpy();ax.scatter(*x.T,s=6,c='#e1e6e9',linewidths=0)
  for name,marker,color in [('Joint index','o',TEAL),('WSM','s',YELLOW)]:
   w=weights(g[name].to_numpy(),k);ids=w>0;ax.scatter(x[ids,0],x[ids,1],s=30 if marker=='o' else 17,marker=marker,facecolors='none',edgecolors=color,linewidths=.8)
   for c,a,b,z in zip(g.Composition,x[:,0],x[:,1],w):source.append(dict(panel='D',Composition=c,n_metals=n,p_B=a,p_E=b,method=name,selection_allocation=z,k=k))
 new=master[master.this_work.astype(str).str.lower()=='true'].merge(p,on=['Composition','n_metals'],how='left')
 ax.scatter(new.p_B,new.p_E,marker='*',s=58,c='#303a42',edgecolors='white',linewidths=.5,zorder=5)
 for _,r in new.iterrows():
  label=r['sample'].replace('HEC9 ','9: ').replace('HEC10 ','10: ')
  offsets={'9: Re':(-23,-15),'9: Sc':(-25,-13),'9: Y':(-22,-11),'10: Re+Sc':(-43,-10),'10: Re+Y':(-43,-8),'10: Sc+Y':(-43,-12)}
  ax.annotate(label,(r.p_B,r.p_E),xytext=offsets.get(label,(3,4)),textcoords='offset points',fontsize=6,bbox=dict(facecolor='white',edgecolor='none',alpha=.75,pad=.2))
 axes_style(ax);ax.set_title('D  Full-order top 10% and six measured specimens',loc='left',fontweight='bold')
 ax.legend(handles=[Line2D([],[],marker='o',ls='',mfc='none',mec=TEAL,label='Joint index'),Line2D([],[],marker='s',ls='',mfc='none',mec=YELLOW,label='WSM'),Line2D([],[],marker='*',ls='',color='#303a42',label='Measured specimen')],frameon=False,fontsize=6,loc='lower left')
 for ax in aa:ax.set_xlabel('Basin-support favourable percentile');ax.set_ylabel('EFA favourable percentile')
 pd.DataFrame(source).to_csv(F/'figure_M1_plot_data.csv',index=False);save(fig,'figure_M1_computational_objective_space',aa)
def m5():
 d=pd.read_csv(M/'09_chemical_diversity/computational_objective_and_diversity.csv');methods=['Joint index','Raw EFA','WSM','WPM','TOPSIS fixed','Chebyshev','Pareto crowding'];cols=plt.colormaps['viridis'](np.linspace(.04,.91,len(methods)))
 # HEC9 is the primary synthesis-order display. All seven orders and all budgets are tabulated.
 g=d[(d.order==9)&d.method.isin(methods)];spec=[('expected_min_weakest_objective','A  Expected weakest selected objective'),('mean_objective_imbalance','B  Mean selected objective imbalance'),('fraction_both_atleast_0.7','C  Fraction satisfying both percentiles ≥ 0.70'),('front1_recovery','D  First Pareto-front recovery')]
 fig,aa=plt.subplots(2,2,figsize=(8.3,6.8),layout='constrained');aa=aa.ravel()
 for ax,(field,title) in zip(aa,spec):
  for method,color in zip(methods,cols):
   a=g[g.method==method].sort_values('actual_fraction');ax.plot(a.actual_fraction*100,a[field],label=LABELS.get(method,method),color=color,lw=1.4 if method=='Joint index' else 1,marker='o',ms=3 if method=='Joint index' else 2)
  ylabel={'expected_min_weakest_objective':'Expected minimum of min(p_B, p_E)','mean_objective_imbalance':'Mean |p_B − p_E|','fraction_both_atleast_0.7':'Selected fraction','front1_recovery':'First-front recovery'}[field]
  ax.set_title(title,loc='left',fontweight='bold');ax.set_xlabel('HEC9 synthesis budget (% of 220 candidates)');ax.set_ylabel(ylabel);ax.grid(True);ax.set_ylim(-.025,1.025)
 aa[0].legend(fontsize=6,ncol=2,frameon=False);g.to_csv(F/'figure_M5_plot_data.csv',index=False);save(fig,'figure_M5_compensation_and_Pareto_efficiency',aa)
def m6(s,master):
 cohorts=json.loads((R/'02_experimental_endpoints/cohorts.json').read_text());cohort=next(k for k in cohorts if k.startswith('B_complete_vector_retention'));ids=cohorts[cohort];o=master.set_index('record_id').loc[ids].reset_index();s=s.set_index('Composition');methods=METHODS
 vals=np.column_stack([s.loc[o.Composition,m].to_numpy() for m in methods]);ranks=np.column_stack([rankdata(-np.round(vals[:,j],8)) for j in range(len(methods))]);N=len(o);ret=o.r_min.to_numpy();source=[]
 fig,aa=plt.subplots(2,2,figsize=(11.4,8.5),layout='constrained');aa=aa.ravel();ax=aa[0]
 image=ax.imshow(ranks.T,vmin=1,vmax=N,cmap='viridis_r',aspect='auto');ax.set_yticks(range(len(methods)),[LABELS.get(m,m) for m in methods],fontsize=7);ax.set_xticks(range(N),o['sample'],rotation=70,ha='right',fontsize=6);ax.set_title('A  Complete-vector report ranks (n = 9)',loc='left',fontweight='bold');fig.colorbar(image,ax=ax,shrink=.5,label='Predicted priority rank')
 for j,m in enumerate(methods):
  for i,r in o.iterrows():source.append(dict(panel='A',record_id=r.record_id,method=m,rank=ranks[i,j],retention=r.r_min))
 # Fractional Jaccard of exact boundary allocations; this is not an ordinary set Jaccard averaged across coupled tie resolutions.
 k=3;w=np.array([weights(vals[:,j],k) for j in range(len(methods))]);overlap=np.zeros((len(methods),len(methods)))
 for i,j in combinations(range(len(methods)),2):overlap[i,j]=overlap[j,i]=np.minimum(w[i],w[j]).sum()/np.maximum(w[i],w[j]).sum()
 np.fill_diagonal(overlap,1);ax=aa[1];im=ax.imshow(overlap,vmin=0,vmax=1,cmap='viridis',aspect='equal');labels=[LABELS.get(m,m) for m in methods];ax.set_xticks(range(len(methods)),labels,rotation=90,fontsize=6);ax.set_yticks(range(len(methods)),labels,fontsize=6);ax.set_title('B  Fractional shortlist Jaccard at budget k = 3',loc='left',fontweight='bold');fig.colorbar(im,ax=ax,shrink=.5,label='Shortlist Jaccard')
 pd.DataFrame(overlap,index=methods,columns=methods).to_csv(F/'figure_M6B_shortlist_Jaccard.csv')
 budgetfile=M/'04_budget_performance/scalar_results/03_budget_performance/all_budget_metrics.csv';b=pd.read_csv(budgetfile);b=b[b.cohort.str.startswith('B_complete_vector_retention')&(b.endpoint=='retention')&(b.scenario=='unrestricted')&b.method.isin(methods)]
 matrix=b.pivot(index='method',columns='k',values='regret').reindex(methods);ax=aa[2];im=ax.imshow(matrix,aspect='auto',cmap='viridis',vmin=0);ax.set_yticks(range(len(methods)),labels,fontsize=7);ax.set_xticks(range(N),range(1,N+1));ax.set_xlabel('Synthesis budget k (9 reports; 2 source groups)');ax.set_title('C  Experimental mean-retention regret',loc='left',fontweight='bold');fig.colorbar(im,ax=ax,shrink=.5,label='Oracle mean − selected mean')
 b.to_csv(F/'figure_M6C_budget_regret.csv',index=False)
 pairs=[];counts=[];nb=o.Y_present.astype(bool).to_numpy()&o.this_work.astype(bool).to_numpy();ii,jj=np.triu_indices(N,1);a=np.sign(np.round(vals[ii,0],8)-np.round(vals[jj,0],8));dr=np.sign(np.round(ret[ii]-ret[jj],10))
 for z,m in enumerate(methods[1:],1):
  e=np.sign(np.round(vals[ii,z],8)-np.round(vals[jj,z],8));dis=a*e<0;unresolved=(nb[ii]&nb[jj])|(dr==0);win=dis&~unresolved&(a==dr);loss=dis&~unresolved&(e==dr)
  counts.append(dict(method=m,joint_correct=int(win.sum()),comparator_correct=int(loss.sum()),unresolved=int((dis&unresolved).sum()),strict_disagreements=int(dis.sum())))
  for t in np.flatnonzero(dis):pairs.append(dict(method=m,record_A=o.record_id.iloc[ii[t]],record_B=o.record_id.iloc[jj[t]],delta_retention=ret[ii[t]]-ret[jj[t]],joint_correct=bool(win[t]),comparator_correct=bool(loss[t]),unresolved=bool(unresolved[t])))
 ax=aa[3];ct=pd.DataFrame(counts);y=np.arange(len(ct));ax.barh(y,ct.joint_correct,color=TEAL,label='Joint index correct');ax.barh(y,ct.comparator_correct,left=ct.joint_correct,color=PURPLE,label='Comparator correct');ax.barh(y,ct.unresolved,left=ct.joint_correct+ct.comparator_correct,color=YELLOW,label='Unresolved');ax.invert_yaxis();ax.set_yticks(y,[LABELS.get(m,m) for m in ct.method],fontsize=7);ax.set_xlabel('Strict score-disagreement pairs (shared specimens)');ax.set_title('D  Consequential numerical ordering disagreements',loc='left',fontweight='bold');ax.grid(axis='x');ax.legend(fontsize=6,frameon=False,loc='lower right')
 pd.DataFrame(pairs).to_csv(F/'figure_M6D_disagreement_pairs.csv',index=False);ct.to_csv(F/'figure_M6D_disagreement_counts.csv',index=False);pd.DataFrame(source).to_csv(F/'figure_M6A_rank_data.csv',index=False);save(fig,'figure_M6_experimental_ranking_equivalence',aa)
def main():
 s=pd.read_csv(M/'02_deterministic_rankings/candidate_MCDM_scores.csv',float_precision='round_trip');p=pd.read_csv(M/'03_pareto_analysis/objective_coordinates_and_fronts.csv');o=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv',float_precision='round_trip')
 m1(s,p,o);m5();m6(s,o);print('M1, M5, M6 figures and all panels exported',flush=True)
if __name__=='__main__':main()
