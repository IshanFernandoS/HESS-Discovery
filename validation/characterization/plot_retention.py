"""Regenerate numerical figure panels; final manuscript layouts are separately assembled."""
from pathlib import Path
import argparse,subprocess,sys,os
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
R=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--all-components',action='store_true');a=ap.parse_args()
 out=R/'results/figure_sources';out.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':9,'axes.linewidth':.7})
 d=pd.read_csv(R/'Supplementary_Data_1/screening/retention_records.csv')
 columns=[('joint_index','Joint-selection index'),('Predicted_EFA','Predicted EFA (inverse eV/atom)'),('Basin_score','Filter-1 support')]
 fig,axes=plt.subplots(2,3,figsize=(10,6),layout='constrained')
 for row,(endpoint,label) in enumerate([('r_min','Reported matrix-cation ratio'),('N_eff_over_n','Effective cation number / n')]):
  g=d[d[endpoint].notna()]
  for col,(score,xlabel) in enumerate(columns):
   ax=axes[row,col]
   for _,v in g.iterrows():
    own=bool(v.this_work);partial=v.endpoint_classification!='complete_vector_minimum'
    ax.scatter(v[score],v[endpoint],marker='o' if own else 'D' if partial and endpoint=='r_min' else 's',s=32,c=[plt.get_cmap('viridis')((v.n_metals-5)/6)],edgecolors='.25',linewidths=.5)
   ax.set(xlabel=xlabel,ylabel=label);ax.grid(color='.92',linewidth=.5);ax.set_axisbelow(True)
   ax.text(.03,.95,'rho = %.3f; N = %d'%(spearmanr(g[score],g[endpoint]).statistic,len(g)),transform=ax.transAxes,va='top')
 for ext in ['pdf','svg','png']:fig.savefig(out/('Fig5_AB_source_panels.'+ext),dpi=600)
 plt.close(fig);d.to_csv(out/'Fig5_AB_source_data.csv',index=False)
 if a.all_components:
  scripts=['Supplementary_Data_1/analyses/filter_ablation/plot_filter_ablation.py','Supplementary_Data_1/reproduce_source_figures.py','validation/NPJ_COMPUTATIONAL_VALIDATION/05_filter1_benchmarks/plot_phase.py','validation/NPJ_COMPUTATIONAL_VALIDATION/04_hec5_only_gnn/plot_transfer_assembled.py','validation/NPJ_COMPUTATIONAL_VALIDATION/02_candidate_pool_sensitivity/plot_pool_figures.py','validation/NPJ_COMPUTATIONAL_VALIDATION/06_uncertainty_propagation/plot_uncertainty.py','validation/NPJ_BUDGET_DEPENDENT_VALIDATION/plot_budget_figures.py','validation/NPJ_PROCESSING_SENSITIVITY/04_within_chemistry_contrasts/plot_processing.py']
  for s in scripts:print(s,flush=True);subprocess.run([sys.executable,str(R/s)],cwd=R,check=True)
 print('Regenerated numerical source panels. See the package docs/reproducibility.md for assembly scope.')
if __name__=='__main__':main()
