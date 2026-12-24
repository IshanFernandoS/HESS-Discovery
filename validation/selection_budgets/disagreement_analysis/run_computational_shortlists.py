"""Matched computational shortlists, chemical diversity and fixed-draw stability."""
from pathlib import Path
from itertools import combinations
import json, math, time, re, hashlib, os, sys, argparse
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import pandas as pd
from scipy.stats import rankdata,kendalltau
from scipy.special import gammaln
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];D=R/'09_disagreement_analysis'
INPUTS=R/'08_uncertainty_and_robustness/source_inputs'
sys.path.insert(0,str(INPUTS.parent))
from source_inputs.load_inputs import order_scores
FRACTIONS=[.01,.02,.05,.10,.15,.20,.25,.30,.40,.50]
ELEMENTS=['Cr','Hf','Mo','Nb','Re','Sc','Ta','Ti','V','W','Y','Zr']
UNC_METHODS=['Joint index','Raw EFA','Arithmetic mean','Geometric mean','Minimum percentile','Reversed sequence','Simultaneous intersection']
def metals(c):return set(re.findall('[A-Z][a-z]?',c.split(')')[0]))
def q(v):return (rankdata(-np.round(np.asarray(v),8),method='average')-.5)/len(v)
def allocations(v,k):
 v=np.round(np.asarray(v),8);above=rankdata(-v,method='min')-1;ties=rankdata(-v,method='max')-above
 return np.clip((k-above)/ties,0,1)
def seq(b,e):
 qq=q(b);counts=np.zeros(len(b))
 for alpha in np.linspace(.05,.5,40):
  ix=np.flatnonzero(qq<=alpha)
  if len(ix):counts[ix]+=(q(e[ix])[:,None]<=np.linspace(.05,.5,40)).sum(1)
 return (counts/1600-.075625)/.924375
def groups(n):
 result={}
 for frac in FRACTIONS:result.setdefault(max(1,math.ceil(frac*n)),[]).append(frac)
 return result
def choose_log(n,r):
 if r<0 or r>n:return -np.inf
 return gammaln(n+1)-gammaln(r+1)-gammaln(n-r+1)
def chemistry(v,k,inc,dist):
 """Expected coverage and mean pair-Jaccard diversity across uniform boundary ties."""
 rounded=np.round(v,8);cut=np.sort(rounded)[-k];hi=rounded>cut;boundary=rounded==cut
 m,t=hi.sum(),boundary.sum();r=k-m;pr=r/t
 w=hi.astype(float)+pr*boundary
 coverage=0.
 for col in range(inc.shape[1]):
  if inc[hi,col].any():coverage+=1.
  else:
   available=int(t-inc[boundary,col].sum())
   coverage+=1.-np.exp(choose_log(available,r)-choose_log(int(t),r))
 if k>=2:
  numerator=dist[np.ix_(hi,hi)].sum()/2+pr*dist[np.ix_(hi,boundary)].sum()
  if t>=2:numerator+=r*(r-1)/(t*(t-1))*dist[np.ix_(boundary,boundary)].sum()/2
  diversity=numerator/(k*(k-1)/2)
 else:diversity=np.nan
 return w,dict(boundary_tie_candidates=int(t),boundary_slots=int(r),above_boundary=int(m),expected_element_coverage=coverage,expected_pair_Jaccard_diversity=diversity,Y_fraction=float(w@inc[:,ELEMENTS.index('Y')]/k),Cr_fraction=float(w@inc[:,ELEMENTS.index('Cr')]/k))
def paired_computational(s,methods):
 result=[];summary=[];membership=[];definitions=[]
 for order,g in s.groupby('n_metals',sort=True):
  n=len(g);inc=np.array([[e in metals(c) for e in ELEMENTS] for c in g.Composition],int)
  shared=inc@inc.T;dist=1-shared/(2*int(order)-shared);np.fill_diagonal(dist,0)
  scores={m:g[m].to_numpy() for m in methods};scores['Random selection']=np.zeros(n)
  rr={m:rankdata(-np.round(v,8)) for m,v in scores.items()}
  ii,jj=np.triu_indices(n,1);sign={m:np.sign(np.round(v,8)[ii]-np.round(v,8)[jj]) for m,v in scores.items()}
  cache={}
  for a,b in combinations(scores,2):
   tau=kendalltau(scores[a],scores[b]).statistic if np.ptp(scores[a])>0 and np.ptp(scores[b])>0 else np.nan
   rho=np.corrcoef(rr[a],rr[b])[0,1] if np.ptp(rr[a])>0 and np.ptp(rr[b])>0 else np.nan
   cache[a,b]=dict(spearman=rho,kendall_tau_b=tau,identical_rank_positions=int(np.sum(rr[a]==rr[b])),discordant_candidate_pairs=int(np.sum(sign[a]*sign[b]<0)),tied_pairs_A=int(np.sum(sign[a]==0)),tied_pairs_B=int(np.sum(sign[b]==0)))
  for k,fracs in groups(n).items():
   weights={}
   definitions.append(dict(order=int(order),N=n,k=k,actual_fraction=k/n,requested_fractions=json.dumps(fracs)))
   for method,v in scores.items():
    w,chem=chemistry(v,k,inc,dist);weights[method]=w
    assert np.isclose(w.sum(),k)
    row=dict(order=int(order),N=n,k=k,actual_fraction=k/n,requested_fractions=json.dumps(fracs),method=method,**chem)
    summary.append(row)
    for c,x,score in zip(g.Composition,w,v):
     if x>0:membership.append(dict(order=int(order),N=n,k=k,method=method,Composition=c,score=score,selection_allocation=x))
   for a,b in combinations(weights,2):
    wa,wb=weights[a],weights[b];inter=np.minimum(wa,wb).sum();union=np.maximum(wa,wb).sum()
    result.append(dict(order=int(order),N=n,k=k,actual_fraction=k/n,method_A=a,method_B=b,fractional_Jaccard=inter/union,fractional_overlap=inter/k,candidate_turnover=1-inter/k,expected_intersection_independent_tie_resolutions=float(wa@wb),identical_fractional_allocation=bool(np.array_equal(wa,wb)),**cache[a,b]))
  print('static order',int(order),flush=True)
 pd.DataFrame(summary).to_csv(D/'shortlist_chemistry_diversity.csv',index=False)
 pd.DataFrame(result).to_csv(D/'all_method_pair_shortlists.csv',index=False)
 pd.DataFrame(membership).to_csv(D/'all_shortlist_memberships.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 pd.DataFrame(definitions).to_csv(D/'budget_rounding_register.csv',index=False)
 return pd.DataFrame(result)
def derive_draws(g,raw):
 pb=g['Basin percentile'].to_numpy()
 pe=1-(rankdata(-np.round(raw,8),axis=1,method='average')-.5)/len(g)
 return pe,np.sqrt(pb[None,:]*pe)
def seed_predictions(s):
 seeds=[11,23,42,71,101,131,151,173,191,223];out={}
 data=pd.read_csv(INPUTS/'trained_full_pool_predictions.csv.gz',float_precision='round_trip')
 assert len(data)==20*len(s) and not data.duplicated(['arm','seed','Composition']).any()
 for arm in 'AB':
  for seed in seeds:
   g=data[data.arm.eq(arm)&data.seed.eq(seed)]
   assert len(g)==len(s) and set(g.Composition)==set(s.Composition)
   out[arm,seed]=g.set_index('Composition').loc[s.Composition,'EFA'].to_numpy()
 return out
def seed_weights(g,order,positions,allseeds):
 results={}
 for key,values in allseeds.items():
  e=values[positions];b=g['Basin support'].to_numpy();pb=g['Basin percentile'].to_numpy();pe=1-q(e)
  results[key]={'Raw EFA':e,'Joint index':seq(b,e),'Arithmetic mean':(pb+pe)/2,'Geometric mean':np.sqrt(pb*pe),'Minimum percentile':np.minimum(pb,pe),'Reversed sequence':seq(e,b)}
  fb=np.mean(q(b)[:,None]<=np.linspace(.05,.50,40),axis=1);fe=np.mean(q(e)[:,None]<=np.linspace(.05,.50,40),axis=1)
  results[key]['Simultaneous intersection']=(fb*fe-.075625)/.924375
 return results
def uncertainty(s):
 rows=[];members=[];allseeds=seed_predictions(s);maps={'Raw EFA':0,'Joint index':1,'Reversed sequence':2,'Simultaneous intersection':3,'Arithmetic mean':5,'Minimum percentile':6}
 for order,g in s.groupby('n_metals',sort=True):
  n=len(g);positions=g.index.to_numpy()
  scores=order_scores(int(order));assert scores.shape[:2]==(5000,n) and scores.shape[2]>=8
  seedscore=seed_weights(g,int(order),positions,allseeds)
  for method in UNC_METHODS:
   if method=='Geometric mean':
    if scores.shape[2]>=9:v=np.asarray(scores[:,:,8],dtype=float)
    else:_,v=derive_draws(g,np.asarray(scores[:,:,0],dtype=float))
   else:v=np.asarray(scores[:,:,maps[method]],dtype=float)
   # Score ranks preserve the source index quantisation and EFA rounding.
   v=np.round(v,8);above=rankdata(-v,axis=1,method='min')-1;ties=rankdata(-v,axis=1,method='max')-above
   for k,fracs in groups(n).items():
    w=np.clip((k-above)/ties,0,1);w0=allocations(g[method],k)[None,:]
    inter=np.minimum(w,w0).sum(1);uni=np.maximum(w,w0).sum(1);jac=inter/uni;pmem=w.mean(0)
    entry=dict(order=int(order),method=method,N=n,k=k,actual_fraction=k/n,draws=len(v),mean_fractional_Jaccard=float(np.mean(jac)),median_fractional_Jaccard=float(np.median(jac)),p05_fractional_Jaccard=float(np.quantile(jac,.05)),p95_fractional_Jaccard=float(np.quantile(jac,.95)),mean_turnover=float(np.mean(1-inter/k)),identical_fractional_allocation_frequency=float(np.all(w==w0,axis=1).mean()),always_allocated_candidates=int((pmem==1).sum()),never_allocated_candidates=int((pmem==0).sum()))
    rows.append(entry)
    armfreq={}
    for arm in 'AB':
     ww=[allocations(vv[method],k) for key,vv in seedscore.items() if key[0]==arm]
     armfreq[arm]=np.mean(ww,axis=0) if ww else np.full(n,np.nan)
    for j,c in enumerate(g.Composition):members.append(dict(order=int(order),N=n,k=k,method=method,Composition=c,deterministic_allocation=w0[0,j],dropout_membership_frequency=pmem[j],A_membership_frequency=armfreq['A'][j],B_membership_frequency=armfreq['B'][j],A_seeds=sum(key[0]=='A' for key in seedscore),B_seeds=sum(key[0]=='B' for key in seedscore)))
   del v,above,ties
  print('uncertainty order',int(order),flush=True)
 data=pd.DataFrame(members)
 data.to_csv(D/'computational_membership_stability.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
 pd.DataFrame(rows).to_csv(D/'computational_shortlist_stability.csv',index=False)
 contrasts=[]
 keys=['order','N','k','Composition']
 j=data[data.method.eq('Joint index')].set_index(keys)
 for method in ['Raw EFA','Geometric mean','Minimum percentile','Arithmetic mean','Reversed sequence','Simultaneous intersection']:
  c=data[data.method.eq(method)].set_index(keys)
  for direction,mask,stable in [
    ('joint-only',(j.deterministic_allocation==1)&(c.deterministic_allocation==0),(j.dropout_membership_frequency>=.9)&(c.dropout_membership_frequency<=.1)),
    ('comparator-only',(j.deterministic_allocation==0)&(c.deterministic_allocation==1),(j.dropout_membership_frequency<=.1)&(c.dropout_membership_frequency>=.9))]:
   h=pd.DataFrame(dict(comparator=method,direction=direction,index_dropout_membership=j.dropout_membership_frequency,comparator_dropout_membership=c.dropout_membership_frequency,MC_membership_disagreement_stable=stable,deterministic_membership_disagreement=mask))
   h=h[mask].copy()
   if direction=='joint-only':seed=(j.A_membership_frequency>=.8)&(j.B_membership_frequency>=.8)&(c.A_membership_frequency<=.2)&(c.B_membership_frequency<=.2)
   else:seed=(j.A_membership_frequency<=.2)&(j.B_membership_frequency<=.2)&(c.A_membership_frequency>=.8)&(c.B_membership_frequency>=.8)
   h['seed_membership_disagreement_stable']=seed.loc[h.index];h['both_stability_sources_support_disagreement']=h.MC_membership_disagreement_stable&h.seed_membership_disagreement_stable
   contrasts.append(h.reset_index())
 comparisons=pd.concat(contrasts,ignore_index=True)
 measured=pd.read_csv(R/'02_experimental_endpoints/master_observations.csv',usecols=['Composition'])
 comparisons['measured_in_original_cohort']=comparisons.Composition.isin(measured.Composition)
 comparisons.to_csv(D/'confident_computational_disagreements.csv',index=False)
 comparisons.groupby(['order','k','comparator','direction']).agg(n_disagreements=('Composition','size'),MC_stable=('MC_membership_disagreement_stable','sum'),trained_seed_stable=('seed_membership_disagreement_stable','sum'),both_sources_stable=('both_stability_sources_support_disagreement','sum')).reset_index().to_csv(D/'stable_disagreement_counts.csv',index=False)
 return pd.DataFrame(rows),comparisons
def plot(pairwise):
 cols=['Raw EFA','Geometric mean','Minimum percentile'];selected=pairwise[pairwise.method_A.eq('Joint index')&pairwise.method_B.isin(cols)].copy()
 # Source ordering places Joint index first, but handle either orientation.
 rev=pairwise[pairwise.method_B.eq('Joint index')&pairwise.method_A.isin(cols)].copy();rev=rev.rename(columns={'method_A':'method_B','method_B':'method_A'})
 selected=pd.concat([selected,rev],ignore_index=True)
 selected.to_csv(R/'11_figures/figure6_computational_shortlist_source.csv',index=False)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42})
 palette=plt.get_cmap('viridis');orders=sorted(selected.order.unique());colors={n:palette(.08+.8*i/(len(orders)-1)) for i,n in enumerate(orders)}
 def line(ax,method,letter):
  h=selected[selected.method_B.eq(method)]
  for n,g in h.groupby('order'):
   ax.plot(g.actual_fraction,g.fractional_Jaccard,lw=1,marker='o',ms=2.5,color=colors[n],label=f'HEC{n}')
  ax.set(xlim=(0,.52),ylim=(-.02,1.02),xlabel='Selected fraction',ylabel='Fractional shortlist Jaccard')
  ax.set_title(letter+'  Index versus '+{'Raw EFA':'EFA','Geometric mean':'geometric mean','Minimum percentile':'minimum percentile'}[method],loc='left',fontsize=9);ax.grid(color='.93');ax.set_axisbelow(True)
 def matrix(ax):
  rows=[]
  for n in orders:
   row=[]
   for m in cols:
    z=selected[selected.order.eq(n)&selected.method_B.eq(m)];target=max(1,math.ceil(.1*z.N.iloc[0]));row.append(z[z.k==target].fractional_Jaccard.iloc[0])
   rows.append(row)
  rows=np.array(rows);im=ax.imshow(rows,vmin=0,vmax=1,cmap='viridis',aspect='auto')
  ax.set_yticks(np.arange(len(orders)),[f'HEC{n}' for n in orders]);ax.set_xticks(range(3),['EFA','Geometric','Minimum']);ax.set_title('D  Top-10% shortlist overlap',loc='left',fontsize=9)
  for i in range(len(orders)):
   for j in range(3):ax.text(j,i,f'{rows[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if rows[i,j]<.55 else 'black')
  return im
 fig,axes=plt.subplots(2,2,figsize=(7.2,5.6),layout='constrained')
 for ax,m,l in zip(axes.flat,cols,'ABC'):line(ax,m,l)
 axes[0,0].legend(ncol=3,fontsize=6,frameon=False)
 im=matrix(axes[1,1]);fig.colorbar(im,ax=axes[1,1],label='Fractional Jaccard')
 for ext in ['pdf','svg','png']:fig.savefig(R/f'11_figures/figure6_computational_shortlists.{ext}',dpi=600)
 plt.close(fig)
 for letter in 'ABCD':
  fig,ax=plt.subplots(figsize=(3.8,3.1),layout='constrained')
  if letter=='D':im=matrix(ax);fig.colorbar(im,ax=ax,label='Fractional Jaccard')
  else:line(ax,cols['ABC'.index(letter)],letter);ax.legend(ncol=3,fontsize=6,frameon=False)
  for ext in ['pdf','svg','png']:fig.savefig(R/f'11_figures/figure6_panel{letter}.{ext}',dpi=600)
  plt.close(fig)
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--recompute-uncertainty',action='store_true',help='Rebuild all 5000-draw uncertainty summaries from standalone saved raw predictions.')
 parser.add_argument('--skip-plots',action='store_true',help='Retain already generated figures when refreshing numerical summaries.')
 options=parser.parse_args()
 start=time.perf_counter();D.mkdir(exist_ok=True)
 params=dict(fractions=FRACTIONS,budget_rounding='ceiling, at least one; duplicate integer budgets merged',tie_treatment='uniform boundary allocation; fractional Jaccard and exact expected intersection across independently resolved boundary ties',chemical_diversity='expected pairwise Jaccard distance over a uniform tied shortlist; conditional pair inclusion calculated exactly',coverage='expected count of represented elements via hypergeometric absence probabilities',MC_draws=5000,MC_stable_membership_bounds=[.9,.1],trained_seed_bounds=[.8,.2],scope='computational scores and chemical membership only')
 (D/'analysis_definitions.json').write_text(json.dumps(params,indent=2))
 file=R/'01_screening_methods/candidate_scores.csv';s=pd.read_csv(file,float_precision='round_trip');methods=[c for c in s if c not in ['Composition','n_metals']]
 s['n_metals']=s.n_metals.astype(int)
 if (D/'all_method_pair_shortlists.csv').exists():pairwise=pd.read_csv(D/'all_method_pair_shortlists.csv')
 else:pairwise=paired_computational(s,methods)
 if not options.recompute_uncertainty and (D/'computational_shortlist_stability.csv').exists() and (D/'confident_computational_disagreements.csv').exists():
  stability=pd.read_csv(D/'computational_shortlist_stability.csv');contrasts=pd.read_csv(D/'confident_computational_disagreements.csv')
 else:stability,contrasts=uncertainty(s)
 if not options.skip_plots:plot(pairwise)
 line=['# Full computational shortlist comparison','','All outcomes in this section are computational shortlist properties. The 3301 candidates retain their frozen original scores. Budgets use the ceiling of each requested fraction within an order, with duplicated integer budgets merged. Boundary ties have uniform fractional membership. Fractional Jaccard describes allocation similarity. Independent-tie expected intersection is also reported. Neither measure assigns a fabrication outcome to an unmeasured candidate.','','Chemical diversity uses expected pairwise Jaccard distance between the constituent-metal sets. Expected elemental coverage uses exact hypergeometric absence probabilities for each boundary tie. Y and Cr frequencies are expected fractions of selected candidates containing those metals.','','MC stability uses the same 5000 frozen-checkpoint dropout draws from the previous validation, with additional trained-seed membership frequencies kept separately. High-confidence membership disagreement requires MC membership frequencies at least0.9 for one method and at most0.1 for the other. Seed support additionally requires at least0.8/at most0.2 in both ten-seed arms. These bounds are descriptive screening criteria.','',f'Across all orders/budgets/comparators, {int(contrasts.MC_membership_disagreement_stable.sum())} candidate-budget disagreement instances meet the MC criterion and {int(contrasts.both_stability_sources_support_disagreement.sum())} meet both source criteria. Repeated candidate/budget rows are dependent.','',f'Execution time {time.perf_counter()-start:.1f} seconds.']
 (D/'FINDINGS.md').write_text('\n'.join(line),encoding='utf8');print('\n'.join(line[-4:]))
if __name__=='__main__':main()
