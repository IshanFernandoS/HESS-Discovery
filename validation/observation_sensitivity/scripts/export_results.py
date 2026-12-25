"""Publication tables and scientific figures from verified LOCO outputs."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
R=Path(__file__).resolve().parents[1];J='Joint-selection index'
ABBR={'Joint-selection index':'Joint index','Raw predicted EFA':'Raw EFA','Within-order EFA percentile':'EFA percentile','Reversed sequential':'Reversed','Independent intersection':'Intersection','Fixed-ideal TOPSIS':'Fixed TOPSIS','Vector-normalized TOPSIS':'Vector TOPSIS','Arithmetic mean':'Arithmetic','Geometric mean':'Geometric','Pareto percentile':'Pareto percentile','Pareto depth':'Pareto depth','Chebyshev':'Chebyshev','VIKOR':'VIKOR'}
PRINCIPAL=['Reversed sequential','Independent intersection','Fixed-ideal TOPSIS','Arithmetic mean','Geometric mean','Within-order EFA percentile','Raw predicted EFA']

def tex_escape(x):
 return str(x).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')

def table(name,df,caption,best_columns=None,groups=None):
 df.to_csv(R/'11_tables'/f'{name}.csv',index=False,float_format='%.17g')
 with pd.ExcelWriter(R/'11_tables'/f'{name}.xlsx',engine='openpyxl') as writer:
  df.to_excel(writer,index=False,sheet_name='Results');ws=writer.sheets['Results'];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for cells in ws.columns:ws.column_dimensions[cells[0].column_letter].width=min(45,max(12,max(len(str(c.value or '')) for c in list(cells)[:300])+2))
  if best_columns:
   from openpyxl.styles import Font
   for col,direction in best_columns.items():
    for _,g in df.groupby(groups,dropna=False) if groups else [(None,df)]:
     v=g[col];best=v.max() if direction=='max' else v.min()
     for idx in g.index[np.abs(v-best)<=1e-12]:ws.cell(row=int(idx)+2,column=list(df.columns).index(col)+1).font=Font(bold=True)
 masks={}
 if best_columns:
  for col,direction in best_columns.items():
   mask=pd.Series(False,index=df.index)
   for _,g in df.groupby(groups,dropna=False) if groups else [(None,df)]:
    best=g[col].max() if direction=='max' else g[col].min();mask.loc[g.index]=abs(g[col]-best)<=1e-12
   masks[col]=mask
 lines=[r'\begingroup\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{longtable}{'+'l'*len(df.columns)+'}',r'\caption{'+tex_escape(caption)+r'}\\',r'\toprule',' & '.join(tex_escape(c.replace('_',' ')) for c in df.columns)+r'\\\midrule\endfirsthead',r'\toprule',' & '.join(tex_escape(c.replace('_',' ')) for c in df.columns)+r'\\\midrule\endhead']
 for i,row in df.iterrows():
  cells=[]
  for c,value in row.items():
   text=f'{value:.5g}' if isinstance(value,(float,np.floating)) and pd.notna(value) else tex_escape(value)
   if c in masks and masks[c].loc[i]:text=r'\textbf{'+text+'}'
   cells.append(text)
  lines.append(' & '.join(cells)+r'\\')
 lines.extend([r'\bottomrule\end{longtable}',r'\endgroup'])
 (R/'11_tables'/f'{name}.tex').write_text('\n'.join(lines),encoding='utf-8')

def save(fig,name,data):
 for ext in ['pdf','svg','png']:fig.savefig(R/'10_figures'/f'{name}.{ext}',dpi=600,facecolor='white')
 data.to_csv(R/'10_figures'/f'{name}_source_data.csv',index=False,float_format='%.17g');plt.close(fig)

def main():
 s=pd.read_csv(R/'06_paired_comparisons/loco_summary.csv');a=pd.read_csv(R/'06_paired_comparisons/aggregate_metrics.csv');r=pd.read_csv(R/'07_rank_stability/rank_stability_summary.csv');inf=pd.read_csv(R/'06_paired_comparisons/composition_influence.csv');assoc=pd.read_csv(R/'08_correlation_sensitivity/association_loco_summary.csv');det=pd.read_csv(R/'08_correlation_sensitivity/deterministic_associations.csv');defs=pd.read_csv(R/'01_input_inventory/method_definitions.csv');methods=defs.loc[defs.role.eq('primary'),'method'].tolist()
 # Table A: all 20 explicitly identified methods, complete baselines in all 3 cohorts.
 t=a[(a.omitted=='NONE')&(a['mode']=='numerical')&a.cohort.ne('Wang_source_three')].pivot_table(index=['cohort','method','role'],columns=['endpoint','metric'],values='value').reset_index();t.columns=['_'.join(x).strip('_') if isinstance(x,tuple) else x for x in t.columns]
 for col in t.columns:
  if 'at3' in col:t[col]*=100
 best={c:('min' if 'regret' in c else 'max') for c in t.columns if c not in ['cohort','method','role']}
 table('Table_A_baseline_reproduction',t,'Original full-cohort benchmark. Recovery values are percentages; means and regret are dimensionless. Primary and diagnostic methods are labelled.',best,['cohort','role'])
 tb=s[(s.cohort=='A_nine')&(s['mode']=='numerical')&(s.endpoint=='r_min')&s.metric.isin(['precision_at3','exact_at3'])].copy()
 tb=tb[['comparator','role','metric','full_cohort_gap','loco_mean','loco_median','loco_min','loco_max','wins','ties','losses','most_influential_omission','maximum_absolute_change']]
 table('Table_B_paired_recovery',tb,'Nine-composition paired omission sensitivity. All recovery differences are percentage points, positive favouring joint selection. Original numerical retention ordering.')
 tc=s[s.metric.eq('budget_average_mean')].copy();table('Table_C_budget_averaged_outcomes',tc,'Paired differences in budget-averaged numerical endpoints across all prespecified cohorts and Y-rank conventions. Full and omitted cohorts average their own nontrivial budgets; see common-budget influence for matched ranges.')
 table('Table_D_method_ranking_stability',r,'Rank stability over omissions. Average ranks are used for ties; primary-only and diagnostic-inclusive rankings are separate.',{'median_loco_rank':'min','best_rank':'min','worst_rank':'min'},['cohort','mode','endpoint','metric','ranking_scope'])
 ei=inf[(inf.cohort=='A_nine')&(inf['mode']=='numerical')&(inf.endpoint=='r_min')&inf.metric.isin(['precision_at3','exact_at3'])&inf.comparator.isin(['Reversed sequential','Geometric mean','Within-order EFA percentile','Raw predicted EFA'])]
 te=ei.pivot(index=['omitted','metric'],columns='comparator',values='loco_gap').reset_index();joint=a[(a.cohort=='A_nine')&(a['mode']=='numerical')&(a.endpoint=='r_min')&(a.method==J)&a.omitted.ne('NONE')].pivot(index='omitted',columns='metric',values='value');te['joint_metric_percent']=[100*joint.loc[row.omitted,row.metric] for row in te.itertuples()]
 rank=pd.read_csv(R/'07_rank_stability/scenario_method_ranks.csv');w=rank[(rank.cohort=='A_nine')&(rank['mode']=='numerical')&(rank.endpoint=='r_min')&(rank.ranking_scope=='primary13')&rank.first_place]
 te['best_primary_method']=['; '.join(w[(w.omitted==row.omitted)&(w.metric==row.metric)].method) for row in te.itertuples()]
 table('Table_E_composition_influence',te,'Primary cohort composition influence. Joint performance is a percentage and comparator gaps are percentage points.')
 tf=s[(s.cohort=='B_Yfree_six')].copy();table('Table_F_Yfree_sensitivity',tf,'Six Y-free compositions and six omissions. Recovery gaps are percentage points; outcome differences are dimensionless.')
 tg=assoc[(assoc['mode']=='numerical')&assoc.comparator.isin(methods)].copy();table('Table_G_deterministic_associations',tg,'Deterministic paired association sensitivity. Spearman and Kendall use all observations; concordance distinguishes all, same-order and cross-order pairs. Outcome ties are excluded from concordance; score ties count one half.')
 # Compact S34 includes all prespecified principal alternatives, with no favourable selection.
 compact=[]
 for method in PRINCIPAL:
  row={'Comparator':ABBR[method]}
  for metric,label in [('precision_at3','P3'),('exact_at3','Exact')]:
   v=tb[(tb.comparator==method)&(tb.metric==metric)].iloc[0];row[label+' full']=v.full_cohort_gap;row[label+' LOCO median [range]']=f'{v.loco_median:.2f} [{v.loco_min:.2f}, {v.loco_max:.2f}]';row[label+' W/T/L']=f'{v.wins}/{v.ties}/{v.losses}'
  compact.append(row)
 table('Table_S34_compact',pd.DataFrame(compact),'Paired LOCO sensitivity of top-three recovery among nine complete-vector compositions. Differences are percentage points; W/T/L counts omit each of the nine compositions once. Both endpoints give identical original and omitted top-three sets under numerical ordering.')
 # Figures: fixed typography, editable vector text, full axis frames and unobtrusive grids.
 plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'axes.linewidth':.7,'xtick.labelsize':7,'ytick.labelsize':7,'svg.fonttype':'none','pdf.fonttype':42,'savefig.bbox':None})
 def style(ax):
  ax.set_axisbelow(True);ax.grid(True,color='#e6eaed',lw=.5);ax.tick_params(direction='in',top=True,right=True)
  for z in ax.spines.values():z.set_color('#68737b')
 teal=plt.colormaps['viridis'](.55);purple=plt.colormaps['viridis'](.12)
 fig,axs=plt.subplots(2,2,figsize=(7.2,5.5),layout='constrained');d=s[(s.cohort=='A_nine')&(s['mode']=='numerical')]
 panels=[('precision_at3','r_min','Precision@3 difference (pp)'),('exact_at3','r_min','Exact recovery difference (pp)'),('budget_average_mean','r_min','Mean retention difference'),('budget_average_mean','N_eff_over_n','Mean evenness difference')]
 for ax,(metric,endpoint,label),letter in zip(axs.flat,panels,'ABCD'):
  z=d[(d.metric==metric)&(d.endpoint==endpoint)].set_index('comparator');v=inf[(inf.cohort=='A_nine')&(inf['mode']=='numerical')&(inf.metric==metric)&(inf.endpoint==endpoint)]
  for y,m in enumerate(PRINCIPAL):
   vv=v[v.comparator==m].loco_gap.to_numpy();offset=np.linspace(-.18,.18,len(vv));ax.scatter(vv,y+offset,s=13,c=[teal],alpha=.6,linewidths=0,zorder=3);ax.scatter(z.loc[m,'full_cohort_gap'],y,marker='D',s=24,color=purple,edgecolor='white',lw=.4,zorder=4)
  ax.axvline(0,color='#7c858d',ls='--',lw=.8);ax.set_yticks(range(len(PRINCIPAL)),[ABBR[x] for x in PRINCIPAL]);ax.invert_yaxis();ax.set_xlabel(label);ax.set_title(f'{letter}  '+('Top-three overlap' if letter=='A' else 'Complete top-three set' if letter=='B' else 'Budget-averaged retention' if letter=='C' else 'Budget-averaged evenness'),loc='left');style(ax)
 axs[0,0].plot([],[],'.',color=teal,label='Individual omission');axs[0,0].plot([],[],'D',color=purple,ms=4,label='Full cohort');axs[0,0].legend(frameon=False,fontsize=6,loc='upper right')
 save(fig,'Figure_A_paired_omission_sensitivity',inf[(inf.cohort=='A_nine')&(inf['mode']=='numerical')])
 fig,axs=plt.subplots(2,1,figsize=(8.4,6),layout='constrained');heat=inf[(inf.cohort=='A_nine')&(inf['mode']=='numerical')&(inf.endpoint=='r_min')]
 for ax,metric,title in zip(axs,['precision_at3','exact_at3'],['A  Precision@3 difference (pp)','B  Exact recovery difference (pp)']):
  p=heat[(heat.metric==metric)&heat.comparator.isin(methods)].pivot(index='omitted',columns='comparator',values='loco_gap');p=p[[x for x in methods if x!=J]];lim=max(abs(p.min().min()),abs(p.max().max()));im=ax.imshow(p.to_numpy(),cmap='BrBG',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto');ax.set_xticks(range(p.shape[1]),[ABBR[x] for x in p.columns],rotation=35,ha='right',fontsize=6.5);ax.set_yticks(range(len(p)),p.index,fontsize=6.5);ax.set_title(title,loc='left');fig.colorbar(im,ax=ax,pad=.015,label='Joint − comparator (pp)',fraction=.025)
  for y in range(len(p)):
   for x in range(p.shape[1]):ax.text(x,y,f'{p.iloc[y,x]:.1f}',ha='center',va='center',fontsize=5.6,color='white' if abs(p.iloc[y,x])>.65*lim else '#182129')
 save(fig,'Figure_B_composition_influence',heat)
 b=pd.read_csv(R/'06_paired_comparisons/per_budget_metrics.csv');b=b[(b.cohort=='A_nine')&(b['mode']=='numerical')];curves=[J,'Reversed sequential','Geometric mean','Raw predicted EFA','Within-order EFA percentile'];colours=[plt.colormaps['viridis'](x) for x in [.52,.12,.78,.30,.95]]
 fig,axs=plt.subplots(2,2,figsize=(7.2,5.3),layout='constrained')
 for ax,(metric,endpoint,label),letter in zip(axs.flat,[('selected_mean','r_min','Mean minimum retention'),('selected_mean','N_eff_over_n','Mean normalized effective cation number'),('precision','r_min','Precision@k (%)'),('exact_recovery','r_min','Exact top-k recovery (%)')],'ABCD'):
  scale=100 if metric in ['precision','exact_recovery'] else 1
  for m,c in zip(curves,colours):
   z=b[(b.method==m)&(b.metric==metric)&(b.endpoint==endpoint)];full=z[z.omitted=='NONE'];o=z[z.omitted!='NONE'].groupby('k')['mean'].agg(['min','max']);ax.fill_between(o.index,o['min']*scale,o['max']*scale,color=c,alpha=.10,lw=0);ax.plot(full.k,full['mean']*scale,'o-',ms=2.5,lw=1,color=c,label=ABBR[m])
  ax.set_xlabel('Synthesis budget, k');ax.set_ylabel('Mean normalized effective\ncation number' if endpoint=='N_eff_over_n' else label);ax.set_xticks(range(1,9));ax.set_title(f'{letter}  '+('Mean compositional evenness' if endpoint=='N_eff_over_n' else label),loc='left',fontsize=8);style(ax)
 axs[0,0].legend(frameon=False,fontsize=6);fig.supxlabel('Lines: full cohort (k = 1–8); shading: omission minima–maxima (k = 1–7), not confidence intervals',fontsize=6.8)
 save(fig,'Figure_C_synthesis_budgets',b[b.method.isin(curves)])
 rr=pd.read_csv(R/'07_rank_stability/scenario_method_ranks.csv');rr=rr[(rr.cohort=='A_nine')&(rr['mode']=='numerical')&(rr.ranking_scope=='primary13')]
 fig,axs=plt.subplots(2,2,figsize=(7.2,6.4),layout='constrained')
 for ax,(metric,endpoint,label),letter in zip(axs.flat,panels,'ABCD'):
  metric='budget_average_mean' if metric=='budget_average_mean' else metric;z=rr[(rr.metric==metric)&(rr.endpoint==endpoint)]
  for y,m in enumerate(methods):
   v=z[(z.method==m)&z.omitted.ne('NONE')]['rank'].to_numpy();full=z[(z.method==m)&z.omitted.eq('NONE')]['rank'].iloc[0];ax.scatter(v,y+np.linspace(-.18,.18,len(v)),s=10,color=teal,alpha=.6);ax.plot(np.median(v),y,'|',color='black',ms=7);ax.plot(full,y,'D',color=purple,ms=3.2)
  ax.set_yticks(range(len(methods)),[ABBR[x] for x in methods]);ax.invert_yaxis();ax.set_xlim(.4,13.6);ax.set_xticks([1,3,5,7,9,11,13]);ax.set_xlabel('Method rank (1 = best)');ax.set_title(f'{letter}  '+('Precision@3' if letter=='A' else 'Exact recovery' if letter=='B' else 'Mean retention' if letter=='C' else 'Mean evenness'),loc='left');style(ax)
 save(fig,'Figure_D_method_rank_stability',rr)
 print('Tables A–G and compact S34 exported in CSV/XLSX/LaTeX; four figures exported in PDF/SVG/600-dpi PNG with source data.')

if __name__=='__main__':main()
