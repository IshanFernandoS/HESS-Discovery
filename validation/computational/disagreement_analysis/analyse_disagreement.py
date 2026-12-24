"""Fixed-priority, matched-budget and single-substitution contrasts for prospective experiments."""
from pathlib import Path
from itertools import combinations
import re,json,hashlib,os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];D=R/'07_disagreement_analysis'
SOURCE=Path(os.environ.get('HEC_DATA1_ROOT',str(R/'reproducibility/source_data/Supplementary_Data_1')))
ELEMENTS=['Cr','Hf','Mo','Nb','Re','Sc','Ta','Ti','V','W','Y','Zr'];CUTS=np.linspace(.05,.5,40)
METHODS=['Joint index','EFA percentile','Basin percentile','Arithmetic mean','Geometric mean','Harmonic mean','Minimum percentile','Reversed sequence','Simultaneous intersection','Favourable product','Original fixed 0.30 0.50']
def metals(c):return frozenset(re.findall('[A-Z][a-z]?',c.split(')')[0]))
def q(v):return (rankdata(-np.round(np.asarray(v),8),method='average')-.5)/len(v)
def allocation(v,k):
 v=np.round(np.asarray(v),8);above=rankdata(-v,method='min')-1;ties=rankdata(-v,method='max')-above
 return np.clip((k-above)/ties,0,1)
def sequence(b,e):
 keep=q(b);counts=np.zeros(len(b))
 for cut in CUTS:
  ix=np.flatnonzero(keep<=cut)
  if len(ix):counts[ix]+=(q(e[ix])[:,None]<=CUTS).sum(1)
 return (counts/1600-.075625)/.924375

def load():
 s=pd.read_csv(R/'01_screening_baselines/candidate_scores.csv',float_precision='round_trip').set_index('Composition')
 f=pd.read_csv(SOURCE/'screening/frozen_scores_3301.csv',float_precision='round_trip').set_index('Composition').loc[s.index]
 raw=pd.read_csv(SOURCE/'analyses/descriptor_support/inputs/descriptor_inputs.csv',float_precision='round_trip').set_index('Composition').loc[s.index]
 schema=json.loads((SOURCE/'analyses/descriptor_support/inputs/descriptor_schema.json').read_text())
 (D/'descriptor_schema.json').write_text(json.dumps(schema,indent=2))
 for a in schema:s[a['raw_column']]=raw[a['raw_column']]
 for c in ['negative_radius_mismatch','negative_average_enthalpy','negative_formation_gap','negative_CFDI']:s[c]=f[c]
 s['Favourable product']=s['Geometric mean']**2
 s['Y_free']=[not ('Y' in metals(c)) for c in s.index]
 for e in ELEMENTS:s['contains_'+e]=[e in metals(c) for c in s.index]
 full=[]
 for n,g in s.groupby('n_metals'):
  z=g.copy();k=int(f.loc[g.index].reference_sequential_selected.sum())
  for m in METHODS:z['priority_'+m]=1-q(g[m]);z['P_'+m]=allocation(g[m],k)
  z['budget']=k;full.append(z)
 full=pd.concat(full).loc[s.index]
 for p in ['full_pool','Y_free_frozen_priority','Y_free_local_rerank']:
  if p=='full_pool':o=full.copy()
  elif p=='Y_free_frozen_priority':o=full[full.Y_free].copy()
  else:
   parts=[]
   for n,g0 in full[full.Y_free].groupby('n_metals'):
    g=g0.copy();b=g['Basin support'].to_numpy();e=g['Raw EFA'].to_numpy()
    pb,pe=1-q(b),1-q(e);g['EFA percentile']=pe;g['Basin percentile']=pb
    g['Arithmetic mean']=(pb+pe)/2;g['Geometric mean']=np.sqrt(pb*pe);g['Favourable product']=pb*pe;g['Harmonic mean']=2*pb*pe/(pb+pe);g['Minimum percentile']=np.minimum(pb,pe)
    g['Joint index']=sequence(b,e);g['Reversed sequence']=sequence(e,b)
    first=q(b)<=.30;fixed=np.zeros(len(g));fixed[first]=q(e[first])<=.50;g['Original fixed 0.30 0.50']=fixed
    fb=(q(b)[:,None]<=CUTS).mean(1);fe=(q(e)[:,None]<=CUTS).mean(1);g['Simultaneous intersection']=(fb*fe-.075625)/.924375
    k=int(np.ceil(f[f.n_metals==n].reference_sequential_selected.mean()*len(g)))
    for m in METHODS:g['priority_'+m]=1-q(g[m]);g['P_'+m]=allocation(g[m],k)
    g['budget']=k;parts.append(g)
   o=pd.concat(parts)
  o['pool']=p
  yield o

def classification(t):
 rows=[];summary=[];enrich=[];desc=[]
 rawcols=['Average Formation Enthalpy','Formation Gap','Electronegativity Mismatch','Carbon Affinity','Minimum Carbide Melting Point','Average Valence Count','Carbide Formation Deviation Index','Metastable Segregation Index','negative_radius_mismatch']
 for alpha in [.05,.1,.15,.2,.25,.3]:
  z=t.copy();pE=z['priority_EFA percentile'];pI=z['priority_Joint index'];pB=z['priority_Basin percentile']
  hiE=pE>=1-alpha;hiI=pI>=1-alpha;lowE=pE<=.5;lowI=pI<=.5
  flags={'A_highE_highI':hiE&hiI,'B_highE_lowI':hiE&lowI,'C_lowE_highI':lowE&hiI,'D_lowE_lowI':lowE&lowI,'highE_lowB':hiE&(pB<=.5),'highB_moderateE':(pB>=1-alpha)&pE.between(.25,.75),'I_priority_gain_ge_0.30':(pI-pE)>=.3,'I_priority_loss_ge_0.30':(pI-pE)<=-.3,'large_I_reverse_gap':abs(pI-z['priority_Reversed sequence'])>=.3,'large_I_minimum_gap':abs(pI-z['priority_Minimum percentile'])>=.3}
  for m in METHODS[1:]:flags['matched_joint_over_'+m]=(z['P_Joint index']==1)&(z['P_'+m]==0);flags['matched_'+m+'_over_joint']=(z['P_'+m]==1)&(z['P_Joint index']==0)
  for name,v in flags.items():z['flag_'+name]=v
  z['high_fraction']=alpha;rows.append(z.reset_index())
  for n,g in z.groupby('n_metals'):
   for name in flags:
    gg=g[g['flag_'+name]];summary.append(dict(pool=g.pool.iloc[0],order=int(n),high_fraction=alpha,flag=name,n=int(len(gg)),n_order=len(g)))
    for e in ELEMENTS:
     prevalence=g['contains_'+e].mean();observed=gg['contains_'+e].mean() if len(gg) else np.nan
     enrich.append(dict(pool=g.pool.iloc[0],order=int(n),high_fraction=alpha,flag=name,element=e,n=len(gg),order_prevalence=prevalence,group_prevalence=observed,enrichment=observed/prevalence if prevalence else np.nan))
    for col in rawcols:desc.append(dict(pool=g.pool.iloc[0],order=int(n),high_fraction=alpha,flag=name,descriptor=col,n=len(gg),mean=gg[col].mean(),median=gg[col].median(),order_mean=g[col].mean()))
 return pd.concat(rows,ignore_index=True),pd.DataFrame(summary),pd.DataFrame(enrich),pd.DataFrame(desc)

def swap_pairs(s):
 mp={metals(c):c for c in s.index};sets={c:metals(c) for c in s.index};elements=set(ELEMENTS);pairs=[];seen=set();lookup=s.to_dict('index')
 spread={int(n):(g['Raw EFA'].std(),g['Basin support'].std()) for n,g in s.groupby('n_metals')}
 for a,ca in mp.items():
  n=len(a)
  for remove in a:
   for insert in elements-a:
    cb=mp.get((a-{remove})|{insert})
    if cb is None:continue
    pair=tuple(sorted((ca,cb)))
    if pair in seen:continue
    seen.add(pair);ia,ib=pair;x,y=lookup[ia],lookup[ib];di=x['Joint index']-y['Joint index']
    if abs(di)<1e-12:di=0.0
    if di<0:ia,ib=ib,ia;x,y=y,x;di=-di
    de=x['Raw EFA']-y['Raw EFA'];db=x['Basin support']-y['Basin support'];se,sb=spread[n]
    z=dict(A=ia,B=ib,order=n,Y_free=('Y' not in sets[ia]|sets[ib]),shared_metals=' '.join(sorted(sets[ia]&sets[ib])),A_only=' '.join(sorted(sets[ia]-sets[ib])),B_only=' '.join(sorted(sets[ib]-sets[ia])),delta_index=di,joint_index_tie=di==0,delta_EFA=de,delta_support=db,joint_vs_EFA_reversal=di>1e-12 and de<0,similar_EFA_different_support=abs(de)<=.1*se and abs(db)>=.5*sb,similar_support_different_EFA=abs(db)<=.1*sb and abs(de)>=.5*se)
    for m in METHODS[1:]:
     delta=x[m]-y[m];z['delta_'+m]=delta;z['joint_vs_'+m+'_reversal']=di>1e-12 and delta<-1e-12
     z['opposed_reference_'+m]=x['P_Joint index']==1 and y['P_Joint index']==0 and x['P_'+m]==0 and y['P_'+m]==1
    z['fixed_screen_vs_EFA_opposed']=x['P_Original fixed 0.30 0.50']==1 and y['P_Original fixed 0.30 0.50']==0 and x['P_EFA percentile']==0 and y['P_EFA percentile']==1
    z['separates_mean_minimum']=z['joint_vs_Arithmetic mean_reversal'] or z['joint_vs_Minimum percentile_reversal']
    pairs.append(z)
 return pd.DataFrame(pairs)

def shortlist(pairs,s):
 base={'Hf','Mo','Nb','Ta','Ti','V','W','Zr'}
 masks=[('index versus EFA and arithmetic mean','arithmetic',pairs.Y_free & pairs.order.eq(9) & pairs.joint_vs_EFA_reversal & pairs['joint_vs_Arithmetic mean_reversal']),
 ('index versus minimum percentile','minimum',pairs.Y_free & pairs.order.eq(9) & pairs['joint_vs_Minimum percentile_reversal']),
 ('original-base HEC10 index versus EFA','EFA',pairs.Y_free & pairs.order.eq(10) & pairs.joint_vs_EFA_reversal & pairs.A.map(lambda c:base<=metals(c)) & pairs.B.map(lambda c:base<=metals(c)))]
 chosen=[];used=set()
 for question,comparator,mask in masks:
  eligible=pairs[mask].sort_values(['delta_index','A','B'],ascending=[False,True,True])
  for row in eligible.to_dict('records'):
   if row['A'] in used or row['B'] in used:continue
   row['design_question']=question;row['design_comparator']=comparator
   chosen.append(row);used|={row['A'],row['B']};break
 assert len(chosen)==3 and len(used)==6
 pairout=pd.DataFrame(chosen);pairout.insert(0,'pair_id',np.arange(1,len(pairout)+1));pairout.to_csv(D/'recommended_pairs.csv',index=False)
 meta=pd.read_csv(SOURCE/'screening/retention_records.csv',usecols=['Composition','this_work'])
 known=set(meta.loc[meta.this_work,'Composition'])
 rows=[]
 for row in pairout.itertuples(index=False):
  for c,role in [(row.A,'index-higher'),(row.B,'index-lower')]:
   z=s.loc[c];d=dict(Composition=c,pair_id=row.pair_id,paired_with=row.B if c==row.A else row.A,role=role,order=int(z.n_metals),B=z['Basin support'],EFA=z['Raw EFA'],EFA_units='(eV per atom)^-1',EFA_percentile=z['EFA percentile'],joint_index=z['Joint index'],joint_percentile=z['priority_Joint index'],arithmetic=z['Arithmetic mean'],geometric=z['Geometric mean'],product=z['Favourable product'],harmonic=z['Harmonic mean'],minimum=z['Minimum percentile'],joint_priority_gain=z['priority_Joint index']-z['priority_EFA percentile'],pair_delta_index=row.delta_index,pair_delta_EFA=row.delta_EFA,separates_mean_minimum=row.separates_mean_minimum,design_question=row.design_question,design_comparator=row.design_comparator,scientific_reason='Y-free single-metal contrast targeting '+row.design_question,precursor_feasibility='not established from available records',known_this_work_chemistry=c in known)
   for col in ['Average Formation Enthalpy','Formation Gap','Electronegativity Mismatch','Carbon Affinity','Minimum Carbide Melting Point','Average Valence Count','Carbide Formation Deviation Index','Metastable Segregation Index','negative_radius_mismatch']:d[col]=z[col]
   d['reference_original_sequence_selected']=bool(z['P_Original fixed 0.30 0.50']==1)
   d['reference_index_top_budget_allocation']=z['P_Joint index']
   d['reference_EFA_matched_allocation']=z['P_EFA percentile']
   d['pair_opposed_fixed_screen_vs_EFA']=row.fixed_screen_vs_EFA_opposed
   d['target_comparator_priority']=z['priority_'+{'EFA':'EFA percentile','arithmetic':'Arithmetic mean','minimum':'Minimum percentile'}[row.design_comparator]]
   rows.append(d)
 return pd.DataFrame(rows),pairout

def append_stability(candidates,pairs,s):
 notes=[];path=R/'06_uncertainty_propagation/composition_uncertainty.csv'
 if path.exists():
  u=pd.read_csv(path).set_index(['Composition','method'])
  for method in ['EFA','joint']:
   for col in ['mean','median','sd','p05','p95','rank_sd','top10_frequency','reference_selection_frequency','zero_selection_frequency']:
    if col in u:
     candidates[method+'_'+col]=[u.loc[(c,method),col] for c in candidates.Composition]
  notes.append('Complete-pool MC-dropout summaries are joined to the candidates.')
 else:notes.append('Complete-pool MC-dropout summaries were unavailable when this table was generated. Rerun the script after composition_uncertainty.csv is produced.')
 pairrows=[];seedrows=[]
 for row in pairs.itertuples(index=False):
  order=int(row.order);path=R/f'06_uncertainty_propagation/scores_order{order}.npy'
  z={'pair_id':row.pair_id,'A':row.A,'B':row.B,'order':order}
  if path.exists():
   v=np.load(path,mmap_mode='r');ordered=s[s.n_metals==order].index;ia,ib=ordered.get_indexer([row.A,row.B]);de=np.round(v[:,ia,0],8)-np.round(v[:,ib,0],8);di=np.round(v[:,ia,1],8)-np.round(v[:,ib,1],8)
   m={'EFA':0,'arithmetic':5,'minimum':6}[row.design_comparator];dc=np.round(v[:,ia,m],8)-np.round(v[:,ib,m],8)
   z['dropout_fraction_targeted_reversal']=float(np.mean((di>0)&(dc<0)));z['dropout_target_comparator']=row.design_comparator
   z.update(dropout_sweeps=len(de),dropout_fraction_original_EFA_order=float(np.mean(np.sign(de)==np.sign(row.delta_EFA))),dropout_fraction_original_index_order=float(np.mean(di>0)),dropout_fraction_strict_index_EFA_reversal=float(np.mean(de*di<0)),dropout_index_tie_fraction=float(np.mean(di==0)))
  for arm in ['A','B']:
   comparisons=[]
   for seed in [11,23,42,71,101,131,151,173,191,223]:
    predpath=R/f'04_hec5_only_gnn/task2/{arm}_{seed}/predictions_3301.csv'
    if not predpath.exists() or not (predpath.parent/'frozen.json').exists():continue
    lock=json.loads((predpath.parent/'frozen.json').read_text());assert hashlib.sha256(predpath.read_bytes()).hexdigest()==lock['sha256'][predpath.name]
    p=pd.read_csv(predpath,float_precision='round_trip').set_index('Composition');ef=p.loc[s.index,'gnn'].to_numpy();ix=s.index.get_indexer([row.A,row.B]);di=np.empty(len(s));g=s[s.n_metals==order];pos=s.index.get_indexer(g.index);vals=sequence(g['Basin support'].to_numpy(),ef[pos]);i,j=g.index.get_indexer([row.A,row.B]);de=ef[ix[0]]-ef[ix[1]];dd=vals[i]-vals[j]
    pe=1-q(ef[pos]);pb=g['Basin percentile'].to_numpy();comparator={'EFA':ef[pos],'arithmetic':(pe+pb)/2,'minimum':np.minimum(pe,pb)}[row.design_comparator];dc=comparator[i]-comparator[j]
    comparisons.append((de,dd,dc));seedrows.append(dict(pair_id=row.pair_id,arm=arm,seed=seed,A=row.A,B=row.B,delta_EFA=de,delta_index=dd,original_EFA_order=np.sign(de)==np.sign(row.delta_EFA),delta_comparator=dc,design_comparator=row.design_comparator,targeted_reversal=dd>0 and dc<0,original_index_order=dd>0,strict_reversal=de*dd<0))
   if comparisons:
    a=np.array(comparisons);z.update({arm+'_trained_seeds':len(a),arm+'_fraction_original_EFA_order':float((np.sign(a[:,0])==np.sign(row.delta_EFA)).mean()),arm+'_fraction_original_index_order':float((a[:,1]>0).mean()),arm+'_fraction_strict_reversal':float((a[:,0]*a[:,1]<0).mean()),arm+'_fraction_targeted_reversal':float(((a[:,1]>0)&(a[:,2]<0)).mean())})
  pairrows.append(z)
 stability=pd.DataFrame(pairrows)
 stable=np.full(len(stability),np.nan);complete=np.zeros(len(stability),bool)
 for i,row in stability.iterrows():
  complete[i]=row.get('A_trained_seeds',0)==10 and row.get('B_trained_seeds',0)==10 and row.get('dropout_sweeps',0)==5000
  if complete[i]:stable[i]=row['dropout_fraction_targeted_reversal']>=.9 and row['A_fraction_targeted_reversal']>=.8 and row['B_fraction_targeted_reversal']>=.8
 stability['stability_complete']=complete;stability['stable_targeted_disagreement']=stable
 stability.to_csv(D/'recommended_pair_stability.csv',index=False);pd.DataFrame(seedrows).to_csv(D/'recommended_pair_seed_predictions.csv',index=False)
 candidates=candidates.merge(stability.drop(columns=['A','B','order']),on='pair_id',validate='many_to_one')
 return candidates,stability,notes

def main():
 D.mkdir(exist_ok=True)
 (D/'definitions.json').write_text(json.dumps(dict(high_fractions=[.05,.1,.15,.2,.25,.3],low_priority_maximum=.5,large_priority_gap=.3,rounding_decimals=8,matched_budget='original fixed sequential selected count within each cation order, fractional tie allocation',shortlist='three disjoint Y-free single-substitution pairs: HEC9 EFA/mean reversal; HEC9 minimum reversal; original-base HEC10 EFA reversal. Largest index gap within each eligible unused set. No retention outcomes.'),indent=2))
 pools=list(load());full=pools[0];allinfo=pd.concat([x.reset_index() for x in pools],ignore_index=True)
 allinfo['priority_change']=allinfo['priority_Joint index']-allinfo['priority_EFA percentile']
 allinfo.to_csv(D/'matched_budget_memberships.csv',index=False)
 cats=[];sums=[];enrich=[];desc=[]
 for t in pools:
  a,b,c,d=classification(t);cats.append(a);sums.append(b);enrich.append(c);desc.append(d)
 pd.concat(cats).to_csv(D/'candidate_priority_flags.csv.gz',index=False)
 summary=pd.concat(sums);summary.to_csv(D/'priority_group_counts.csv',index=False)
 pd.concat(enrich).to_csv(D/'element_enrichment.csv',index=False);pd.concat(desc).to_csv(D/'descriptor_group_comparison.csv',index=False)
 allinfo.sort_values(['pool','n_metals','priority_change'],ascending=[True,True,False]).to_csv(D/'priority_change_all_candidates.csv',index=False)
 original=full;local=pools[2];pd.DataFrame({'Composition':local.index,'order':local.n_metals,'frozen_EFA_percentile':original.loc[local.index,'EFA percentile'],'local_EFA_percentile':local['EFA percentile'],'frozen_B_percentile':original.loc[local.index,'Basin percentile'],'local_B_percentile':local['Basin percentile'],'frozen_joint_index':original.loc[local.index,'Joint index'],'local_joint_index':local['Joint index']}).to_csv(D/'Y_free_local_reranking.csv',index=False)
 pairs=swap_pairs(full);pairs.to_csv(D/'all_single_substitution_pairs.csv',index=False)
 pairs[pairs.Y_free & pairs['joint_vs_Minimum percentile_reversal']].sort_values(['order','delta_index'],ascending=[True,False]).groupby('order',sort=True).head(3).to_csv(D/'alternative_minimum_contrasts.csv',index=False)
 # Six candidates form exactly three disjoint pairs, with deterministic ordering.
 candidates,recommended=shortlist(pairs,full);candidates,stable,notes=append_stability(candidates,recommended,full)
 candidates.to_csv(D/'candidate_shortlist_extended.csv',index=False);candidates.to_csv(R/'reports/08_FUTURE_EXPERIMENTAL_SHORTLIST.csv',index=False)
 controls=[]
 for n in [6,7,9,10]:
  g=full[(full.n_metals==n)&full.Y_free]
  for role,ix in [('high-index control',g['Joint index'].idxmax()),('low-index control',g['Joint index'].idxmin())]:controls.append(dict(role=role,Composition=ix,order=n,index=full.at[ix,'Joint index'],EFA=full.at[ix,'Raw EFA'],reason='Deterministic Y-free index extreme at fixed order'))
 pd.DataFrame(controls).to_csv(D/'controls_and_DFT_references.csv',index=False)
 dft=pairs[pairs.Y_free & pairs.order.isin([6,7]) & pairs.joint_vs_EFA_reversal].sort_values(['separates_mean_minimum','delta_index'],ascending=[False,False]).head(5);dft.to_csv(D/'secondary_HEC6_HEC7_pairs.csv',index=False)
 base={'Hf','Mo','Nb','Ta','Ti','V','W','Zr'}
 baseinfo=allinfo[(allinfo.pool=='full_pool')&allinfo.Composition.map(lambda c:base<=metals(c))];baseinfo.to_csv(D/'original_base_candidates.csv',index=False)
 bp=pairs[pairs.A.map(lambda c:base<=metals(c)) & pairs.B.map(lambda c:base<=metals(c))];bp.to_csv(D/'original_base_single_substitution_pairs.csv',index=False)
 plot(full,summary,candidates)
 counts=[]
 for n,g in pairs.groupby('order'):
  counts.append(dict(order=n,all_single_swaps=len(g),Y_free_swaps=int(g.Y_free.sum()),Y_free_EFA_reversals=int((g.Y_free & g.joint_vs_EFA_reversal).sum()),Y_free_opposed_integrated_budget=int((g.Y_free & g['opposed_reference_EFA percentile']).sum()),Y_free_opposed_fixed_screen_budget=int((g.Y_free & g.fixed_screen_vs_EFA_opposed).sum()),Y_free_reversal_mean=int((g.Y_free & g['joint_vs_Arithmetic mean_reversal']).sum()),Y_free_reversal_minimum=int((g.Y_free & g['joint_vs_Minimum percentile_reversal']).sum())))
 pd.DataFrame(counts).to_csv(D/'pair_count_summary.csv',index=False)
 pairs[pairs.Y_free & pairs.order.eq(9) & pairs.fixed_screen_vs_EFA_opposed].to_csv(D/'historical_sixteen_fixed_budget_pairs.csv',index=False)
 lines=['# Disagreement analysis findings','','All candidate sets use the original 3301-candidate score vectors. Full-pool priorities are retained when filtering the Y-free subset. A separate local sensitivity recomputes the grid index and all component priorities inside the Y-free universe. High priority means favourable midrank percentile >= 1-alpha, low priority means percentile <= 0.50. Alpha ranges across 0.05, 0.10, 0.15, 0.20, 0.25 and 0.30. Categories are separate boolean flags and may overlap. Matched reference allocations use the original sequential selection count per order and fractional allocation at tied boundaries.','', 'The shortlist contains exactly six distinct Y-free compositions in three disjoint single-substitution pairs. Its frozen selection rule targets three questions in order: an HEC9 index/EFA/arithmetic reversal, a disjoint HEC9 index/minimum reversal, and an HEC10 index/EFA reversal preserving the original eight-metal base. Each step maximizes the index gap among eligible unused pairs. No experimental retention values enter selection.','',*notes,'','| Pair | Joint-higher | EFA-higher | Order | Index gap | EFA gap | Distinguishes mean/minimum |','|---|---|---|---:|---:|---:|---|']
 for row in recommended.itertuples():lines.append(f'| {row.pair_id} | {row.A} | {row.B} | {row.order} | {row.delta_index:.6f} | {row.delta_EFA:.6f} | {row.separates_mean_minimum} |')
 lines+=['',f'The common HEC8 base has {len(baseinfo[baseinfo.n_metals==9])} ninth-order and {len(baseinfo[baseinfo.n_metals==10])} tenth-order additions. Among base-preserving one-substitution pairs, {int((bp.Y_free & bp.joint_vs_EFA_reversal).sum())} Y-free pairs reverse the original raw-EFA order.','', 'A very high joint priority with a low EFA priority can be sparse because the second screening stage always rewards EFA among retained candidates. It is not mathematically impossible in general: sufficiently low basin support among high-EFA competitors can change the conditional order. Empty categories in the fixed universe are reported as observed counts.','', 'The historical sixteen fixed-budget Y-free HEC9 pairs agree with simple arithmetic/product/minimum combinations. Across all 112 Y-free HEC9 index/EFA reversals, minimum-percentile ranking agrees with the index in every case. Those pairs can distinguish EFA-only screening from a descriptor-containing rule, while the new pair catalogue explicitly identifies any additional contrasts against mean/minimum fusion. Precursors, synthesis feasibility and matrix-retention outcomes remain unmeasured for the new shortlist.','', 'Fresh GNN seed stability and fixed-checkpoint dropout stability concern different uncertainty sources. Nearly constant fresh-model predictions can reorder because of small numerical differences. The seed table retains all available seeds and both training arms. No seed is chosen using measured retention.']
 (D/'FINDINGS.md').write_text('\n'.join(lines),encoding='utf8')
 print(pd.DataFrame(counts).to_string(index=False));print(recommended[['pair_id','A','B','order','delta_index','delta_EFA','separates_mean_minimum']].to_string(index=False));print('\n'.join(notes))

def plot(s,counts,shortlist):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42})
 colors={'A_highE_highI':'#21918c','B_highE_lowI':'#440154','C_lowE_highI':'#3b528b','D_lowE_lowI':'#73ad38'}
 figdir=R/'figures'
 def scatter(ax):
  yfree=s[s.Y_free];ax.scatter(yfree['priority_EFA percentile'],yfree['priority_Joint index'],s=5,c='.8',rasterized=False)
  for n,col in [(9,'#21918c'),(10,'#440154')]:
   h=yfree[yfree.n_metals==n];ax.scatter(h['priority_EFA percentile'],h['priority_Joint index'],s=15,marker='o' if n==9 else 's',facecolors='none',edgecolors=col,label='HEC'+str(n))
  ax.axvline(.8,c='.5',ls='--',lw=.6);ax.axhline(.8,c='.5',ls='--',lw=.6);ax.axvline(.5,c='.7',ls=':',lw=.6);ax.axhline(.5,c='.7',ls=':',lw=.6)
  ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel='Frozen EFA favourable percentile',ylabel='Joint-index favourable percentile');ax.legend(frameon=False,fontsize=7);ax.set_title('A  Y-free priorities',loc='left',fontsize=9)
 def bars(ax):
  z=counts[(counts.pool=='Y_free_frozen_priority')&(counts.high_fraction==.2)&counts.flag.isin(colors)].pivot(index='order',columns='flag',values='n').fillna(0)
  for i,(flag,col) in enumerate(colors.items()):ax.bar(np.arange(len(z))+.18*(i-1.5),z[flag],width=.17,color=col,label={'A_highE_highI':'High EFA / high index','B_highE_lowI':'High EFA / low index','C_lowE_highI':'Low EFA / high index','D_lowE_lowI':'Low EFA / low index'}[flag])
  ax.set_xticks(np.arange(len(z)),z.index.astype(int));ax.set(xlabel='Cation order',ylabel='Candidates at fixed priority cuts');ax.set_title('B  High/low categories',loc='left',fontsize=9);ax.legend(frameon=False,fontsize=5.7,ncol=2)
 def contrast(ax):
  for row in shortlist.groupby('pair_id'):
   k,g=row;x=np.arange(len(g))+2.6*(k-1)
   ax.plot(x,g.joint_percentile,'o-',color='#21918c',lw=.9,ms=3)
   ax.plot(x,g.target_comparator_priority,'s--',color='#440154',lw=.9,ms=3)
  ax.plot([],[],'o-',color='#21918c',label='Joint priority',ms=3);ax.plot([],[],'s--',color='#440154',label='Target comparator',ms=3)
  ax.set_xticks(np.array([.5,3.1,5.7]),['1 Mean','2 Minimum','3 EFA']);ax.set(ylim=(-.02,1.02),ylabel='Favourable percentile');ax.set_title('C  Prospective contrasts',loc='left',fontsize=9);ax.legend(frameon=False,fontsize=7)
 fig,axes=plt.subplots(1,3,figsize=(9.5,3),layout='constrained')
 for ax,fn in zip(axes,[scatter,bars,contrast]):fn(ax)
 for ext in ['pdf','svg','png']:fig.savefig(figdir/f'disagreement_design.{ext}',dpi=600)
 plt.close(fig)
 for letter,fn in zip('ABC',[scatter,bars,contrast]):
  fig,ax=plt.subplots(figsize=(3.8,3.2),layout='constrained');fn(ax)
  for ext in ['pdf','svg','png']:fig.savefig(figdir/f'disagreement_panel{letter}.{ext}',dpi=600)
  plt.close(fig)
 s.reset_index().to_csv(figdir/'disagreement_panelA_source.csv',index=False);counts.to_csv(figdir/'disagreement_panelB_source.csv',index=False);shortlist.to_csv(figdir/'disagreement_panelC_source.csv',index=False)
def refresh():
 full=next(load())
 allpairs=pd.read_csv(D/'all_single_substitution_pairs.csv')
 previous=pd.read_csv(D/'recommended_pairs.csv')
 candidates,pairs=shortlist(allpairs,full)
 assert list(zip(pairs.A,pairs.B))==list(zip(previous.A,previous.B)), 'Frozen pair identities changed'
 candidates,stability,notes=append_stability(candidates,pairs,full)
 candidates.to_csv(D/'candidate_shortlist_extended.csv',index=False)
 candidates.to_csv(R/'reports/08_FUTURE_EXPERIMENTAL_SHORTLIST.csv',index=False)
 plot(full,pd.read_csv(D/'priority_group_counts.csv'),candidates)
 f=D/'FINDINGS.md';body=f.read_text(encoding='utf8').split('## Stability completion')[0]
 body='\n'.join(line for line in body.splitlines() if not line.startswith('Complete-pool MC-dropout summaries'))+'\n'
 body+='The low-EFA/high-joint category is empty in every original order at top-20% versus bottom-half cuts. In the original-priority Y-free HEC9 subset, 20 of 55 candidates are high EFA/high joint and 20 are high EFA/low joint. All 20 of the latter contain Cr, compared with 45/55 Y-free HEC9 candidates overall. These are computational grouping frequencies.\n'
 body+='The second pair targets fine index/minimum ordering among candidates excluded at the original fixed operating point. The third pair targets ordering of two original-base candidates, both selected at that operating point. These differ from a practical acceptance/rejection contrast.\n'
 body+='The first pair has arithmetic-mean score gap -0.002273, and the second has minimum-percentile gap -0.004545, making these fine priority distinctions. HEC10 Re+Sc is a previously characterized anchor in the third pair; the remaining five shortlisted chemistries lack new retention outcomes in this study.\n'
 body+='\n'.join(notes)+'\n'
 cols=['pair_id','A_trained_seeds','B_trained_seeds','A_fraction_targeted_reversal','B_fraction_targeted_reversal','dropout_sweeps','dropout_fraction_targeted_reversal','stability_complete','stable_targeted_disagreement']
 body+='\n\n## Stability completion\n\n'+stability[[c for c in cols if c in stability]].to_csv(index=False)+'\n'
 if stability.stability_complete.all():
  body+=str(int(stability.stable_targeted_disagreement.sum()))+' of '+str(len(stability))+' preselected pairs meet the stable targeted-disagreement criterion on the completed runs. Interpret the shortlist alongside the reported computational sensitivity.\n'
 body+='The stable-disagreement flag requires all ten seeds in each training arm and all 5000 MC-dropout sweeps, plus at least 80% targeted-reversal agreement in each arm and 90% in MC draws. Missing stability inputs leave that flag unassigned. The candidate identities stay fixed.\n'
 f.write_text(body,encoding='utf8')
 print(stability.to_string(index=False))
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--refresh-stability',action='store_true');args=ap.parse_args()
 if args.refresh_stability:refresh()
 else:main()
