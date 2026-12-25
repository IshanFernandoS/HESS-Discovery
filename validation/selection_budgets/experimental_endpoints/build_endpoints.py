"""Recover original reported endpoints and closed-vector sensitivity metrics."""
from pathlib import Path
import json,re,hashlib
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];D=R/'02_experimental_endpoints'
SOURCE=R/'00_data_audit/source_data'
METHODS=['Joint index','Raw EFA','EFA percentile','EFA threshold frequency','EFA matched-budget frequency','Basin support','Basin percentile','Basin threshold frequency','Arithmetic mean','Geometric mean','Harmonic mean','Minimum percentile','Maximum percentile','Rank product','Reversed sequence','Simultaneous intersection','Original fixed 0.30 0.50','Y_absence','negative_radius_mismatch','negative_formation_gap','negative_CFDI','simple_chemistry','negative_radius_ratio','negative_max_radius_mismatch','negative_average_enthalpy','negative_weakest_enthalpy']
def metals(c):return sorted(re.findall('[A-Z][a-z]?',c.split(')')[0]))
def main():
 D.mkdir(exist_ok=True)
 paths={'records':SOURCE/'Supplementary_Data_1/screening/retention_records.csv','vectors':SOURCE/'Supplementary_Data_1/data/figure3/Figure3B_plotted_cation_profiles.csv','matrix_eds':SOURCE/'Supplementary_Data_3/data/matrix_compositions.csv','methods':R/'00_data_audit/frozen_method_score_source.csv'}
 hashes={n:dict(path=str(p.relative_to(R.parent)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n,p in paths.items()}
 rec=pd.read_csv(paths['records'],float_precision='round_trip');vec=pd.read_csv(paths['vectors'],float_precision='round_trip');matrix_eds=pd.read_csv(paths['matrix_eds'],float_precision='round_trip')
 scores=pd.read_csv(paths['methods'],float_precision='round_trip');assert len(scores)==3301
 (R/'01_screening_methods').mkdir(exist_ok=True)
 scores[['Composition','n_metals',*METHODS]].to_csv(R/'01_screening_methods/candidate_scores.csv',index=False,float_format='%.17g')
 counts=scores.groupby('n_metals').size();assert counts.tolist()==[792,924,792,495,220,66,12]
 base=rec.copy();base['n_metals']=base.n_metals.astype(int);base['canonical_chemistry']=base.Composition.map(lambda x:'-'.join(metals(x)));base['Cr_present']=base.Composition.str.contains('Cr');base['source_publication']=base.source;base['source_group']=base.dependency_group
 base['vector_available']=base['sample'].isin(vec['sample']);base['supports_joint_endpoint_common_basis']=base.same_scope_complete_vector_available
 extra=[];raw=[]
 for row in base.itertuples(index=False):
  n=row.n_metals;record=row.record_id;g=vec[vec['sample'].eq(row.sample)]
  dd=dict(record_id=record,nominal_cation_fractions_json=json.dumps({e:1/n for e in metals(row.Composition)},sort_keys=True),processing_route='not itemized in the deposited vector table',N_eff=n*row.N_eff_over_n)
  if len(g):
   assert len(g)==n and set(g.element)==set(metals(row.Composition)) and not g.element.duplicated().any()
   x=g.reported_metal_percent.to_numpy();v=x/x.sum();nom=np.full(n,1/n);rr=n*v;unclosed=n*x/100
   np.testing.assert_allclose(v,g.normalized_cation_fraction,rtol=0,atol=1e-15)
   E=np.exp(-np.sum(v[v>0]*np.log(v[v>0])))/n
   np.testing.assert_allclose(E,row.N_eff_over_n,rtol=0,atol=1e-14)
   if row.same_scope_complete_vector_available:np.testing.assert_allclose(unclosed.min(),row.r_min,rtol=0,atol=1e-14)
   mid=(v+nom)/2
   js=.5*np.sum(v[v>0]*np.log(v[v>0]/mid[v>0]))+.5*np.sum(nom*np.log(nom/mid))
   dd.update(reported_vector_sum_percent=float(x.sum()),reported_cation_percentages_json=json.dumps(dict(zip(g.element,x)),sort_keys=True),normalized_cation_fractions_json=json.dumps(dict(zip(g.element,v)),sort_keys=True),cation_ratios_reported_basis_json=json.dumps(dict(zip(g.element,unclosed)),sort_keys=True),cation_ratios_closed_json=json.dumps(dict(zip(g.element,rr)),sort_keys=True),vector_sampling_scope='; '.join(g.source_location.unique()),vector_source_doi='; '.join(g.source_doi.unique()),vector_r_min_reported_basis=float(unclosed.min()),vector_r_min_closed=float(rr.min()),r_min_closed=float(rr.min()) if row.same_scope_complete_vector_available else np.nan,r_min_reconstructed_reported_basis=float(unclosed.min()) if row.same_scope_complete_vector_available else np.nan,N_eff_reconstructed=E*n,N_eff_over_n_reconstructed=E,mean_absolute_deviation=float(abs(v-nom).mean()),rms_deviation=float(np.sqrt(np.mean((v-nom)**2))),TV_distance=float(.5*abs(v-nom).sum()),second_lowest_retention=float(np.sort(rr)[1]),mean_two_lowest_retention=float(np.sort(rr)[:2].mean()),JS_divergence_nats=float(js))
   for cut in [.1,.2,.5,.8,1.0]:dd[f'fraction_cations_above_{cut:.1f}_nominal']=float(np.mean(rr>=cut))
   if row.this_work:
    sd=matrix_eds[matrix_eds.sample_label.eq(row.sample)&matrix_eds.nominally_present].set_index('element')
    np.testing.assert_allclose(sd.loc[g.element,'mean_metal_cation_at_percent'],x,rtol=0,atol=0)
    dd['cation_regional_SD_percent_json']=json.dumps(sd.sd_metal_cation_at_percent.to_dict(),sort_keys=True)
    dd['cation_uncertainty_interpretation']='between-matrix-region SD; covariance and independent synthesis replicates unavailable'
   for e,xx,pp,ratio in zip(g.element,x,v,rr):raw.append(dict(record_id=record,sample=row.sample,Composition=row.Composition,element=e,reported_metal_percent=xx,normalized_fraction=pp,nominal_fraction=1/n,closed_ratio=ratio,same_basis_as_reported_rmin=bool(row.same_scope_complete_vector_available),source_location='; '.join(g.source_location.unique()),source_doi='; '.join(g.source_doi.unique())))
  extra.append(dd)
 base=base.merge(pd.DataFrame(extra),on='record_id',validate='one_to_one')
 assert len(base)==12 and base.record_id.is_unique and base.Composition.nunique()==11
 assert base.same_scope_complete_vector_available.sum()==9 and base.vector_available.sum()==11 and base.N_eff_over_n.notna().sum()==11
 assert base[base.same_scope_complete_vector_available & base.Y_present.eq(0)].shape[0]==6
 for method in METHODS:base[method]=base.Composition.map(scores.set_index('Composition')[method])
 base.to_csv(D/'master_observations.csv',index=False,float_format='%.17g');pd.DataFrame(raw).to_csv(D/'raw_cation_vectors.csv',index=False,float_format='%.17g')
 c={
 'A_new_six':base.this_work,'B_complete_vector_retention9':base.same_scope_complete_vector_available,
 'C_Y_free_complete_retention6':base.same_scope_complete_vector_available & base.Y_present.eq(0),
 'D_evenness_vectors11':base.vector_available,'E_Y_free_evenness8':base.vector_available & base.Y_present.eq(0),
 'F_common_basis9':base.same_scope_complete_vector_available,'G_literature6':~base.this_work,
 'H_pooled_reports12':np.ones(len(base),bool),'I_distinct_chemistry_mean11':np.ones(len(base),bool),
 'J_Y_free_retention9':base.Y_present.eq(0),'K_Cr_literature5':~base.this_work & base.Cr_present,
 'L_Wang2020_HEC8_3':base.source.eq('Wang 2020'),
 'M_HEC9_new3':base.this_work & base.n_metals.eq(9),'M_HEC10_new3':base.this_work & base.n_metals.eq(10),
 'N_HEC5_reports3':base.n_metals.eq(5),'N_HEC8_reports3':base.n_metals.eq(8),
 'N_HEC9_reports3':base.n_metals.eq(9),'N_HEC10_reports3':base.n_metals.eq(10)}
 cohorts={k:base.loc[v,'record_id'].tolist() for k,v in c.items()};(D/'cohorts.json').write_text(json.dumps(cohorts,indent=2))
 rules={k:dict(n_input_reports=len(ids),n_chemistries=base[base.record_id.isin(ids)].Composition.nunique(),n_source_dependence_groups=base[base.record_id.isin(ids)].dependency_group.nunique(),aggregation='arithmetic mean per canonical chemistry, including Kong25 and Su23' if k.startswith('I_') else 'report-level') for k,ids in cohorts.items()}
 (D/'cohort_rules.json').write_text(json.dumps(rules,indent=2));(R/'00_data_audit/endpoint_source_manifest.json').write_text(json.dumps(hashes,indent=2))
 base[['record_id','sample','r_min','N_eff_over_n','same_scope_complete_vector_available','vector_available','vector_sampling_scope','vector_r_min_reported_basis','vector_r_min_closed','r_min_closed','reported_vector_sum_percent','supports_joint_endpoint_common_basis']].to_csv(D/'endpoint_verification.csv',index=False)
 verification=dict(reports=12,chemistries=11,same_basis_complete_vector_minima=9,complete_vectors_for_evenness=11,Y_free_complete_minima=6,Y_free_evenness=8,rmin_max_abs_reported_basis_error=float(np.nanmax(abs(base.r_min_reconstructed_reported_basis-base.r_min))),evenness_max_abs_error=float(np.nanmax(abs(base.N_eff_over_n_reconstructed-base.N_eff_over_n))),largest_rmin_change_after_closure=float(np.nanmax(abs(base.r_min_closed-base.r_min))))
 (D/'verification.json').write_text(json.dumps(verification,indent=2))
 (D/'FINDINGS.md').write_text("""# Endpoint audit

There are twelve original retention reports, eleven chemistries, nine same-basis complete-vector minima and eleven vectors for compositional evenness. The common endpoint cohort has nine records, including six Y-free records. The evenness cohort has eleven records, including eight Y-free records.

Published minimum-retention values use n times the smallest reported metal-cation percentage divided by 100. Rounded percentage sums range from 99.9 to 100.3, so exact closure changes some minima by up to 0.001629. Original r_min is preserved for the principal published-score comparison. r_min_closed supplies the closure-normalized sensitivity. Entropy/effective number uses fractions normalized by the vector sum and all eleven evenness values reproduce to floating-point precision. These overlapping endpoints share underlying composition measurements.

Kong25 and Su23 retain source-specific Cr ratios 0.291 and 0.1935 as original r_min. Their separately reported complete local vectors instead yield minima 0.287 and 0.230. These vectors support evenness and other local-vector sensitivity endpoints. They are excluded from the primary common-basis joint-endpoint cohort. Wang22 has a Cr-only endpoint and no complete cation vector.

cohorts.json maps each named cohort to original record IDs. I_distinct_chemistry_mean11 lists all twelve input report IDs, with cohort_rules.json requiring arithmetic aggregation by canonical chemistry before evaluation, yielding eleven observations. No representative report is silently selected.

Raw per-element vectors and all supported secondary endpoints are included. Cation standard deviations describe spatial matrix regions for the six new samples. Cross-cation covariance, all region-level vectors and independent synthesis replication are unavailable in the deposited summaries. Measurement closure is respected for derived vector metrics.

Processing routes are unassigned where the deposited vector table provides no information. Source DOI and exact table/figure locations are retained with each vector.
""",encoding='utf8')
 print(json.dumps(verification,indent=2));print({k:len(v) for k,v in cohorts.items()})
if __name__=='__main__':main()
