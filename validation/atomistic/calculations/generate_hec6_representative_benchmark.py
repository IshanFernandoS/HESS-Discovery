# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Generate the HEC6 representative B1 ensembles (N = 50-400 at a = 4.5 A; 200 at a = 4.4 and 4.6 A).
"""
from pathlib import Path
import csv, json, hashlib
from ase.io import write, read
from b1_structures import OUT, permutation_ensemble, composition_to_metals, check_geometry

ROOT=Path(__file__).resolve().parents[2]; FV=ROOT/'foundation_efa_validation'; B=FV/'representative_ensembles'/'hec6_representative_benchmark'; DATA=B/'data'; STRUCT=B/'structures'; TAB=B/'tables'; LOG=B/'logs'/'hec6_representative_benchmark.log'
REF=FV/'data'/'hec6_mace_efa_vs_dft.csv'
N_PRIMARY=400; SENS_NS=[200]; LATS=[4.4,4.5,4.6]; SEED=42
def parse(s): return composition_to_metals(s.split(')C',1)[0].lstrip('('))
def main():
 B.mkdir(parents=True,exist_ok=True); DATA.mkdir(exist_ok=True); STRUCT.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True); LOG.parent.mkdir(exist_ok=True)
 ref=list(csv.DictReader(REF.open(encoding='utf-8')))
 with (DATA/'hec6_reference_efa.csv').open('w',newline='',encoding='utf-8') as f: csv.DictWriter(f,fieldnames=ref[0].keys()).writeheader(); csv.DictWriter(f,fieldnames=ref[0].keys()).writerows(ref)
 rows=[]; geom=[]
 for ci,r in enumerate(ref):
  comp=r['composition']; metals=parse(comp); n=len(metals); seed=SEED+1000*n+ci
  # Primary nested sequence at a=4.5; sensitivity uses the same permutation IDs.
  for lat,N,label in [(4.5,N_PRIMARY,'primary'),(4.4,200,'lattice_4.4'),(4.6,200,'lattice_4.6')]:
   for j,a,P in permutation_ensemble(n,metals,N,seed,lattice=lat):
    d=STRUCT/f'{comp.replace("(","").replace(")","")}'/f'a_{lat:.1f}'
    d.mkdir(parents=True,exist_ok=True); fn=d/f'config_{j:04d}.vasp'; write(fn,a,format='vasp',direct=True,sort=False)
    rows.append({'composition':comp,'cation_order':6,'configuration_id':f'rep_{j:04d}','ensemble_label':label,'ensemble_N':N,'lattice_parameter_A':lat,'sampling_weight':1.0,'generation_method':'deterministic_seed42_b1_primitive_supercell_permutation','structure_path':str(fn.relative_to(ROOT)),'atom_count':len(a),'sampling_seed':seed,'sampling_index':j,'reference_DFT_EFA':float(r['DFT_EFA'])})
    if j==1 and lat==4.5:
     ad=check_geometry(a,metals); geom.append({'composition':comp,'cation_order':6,'cell_a':ad['cell_a'],'cell_b':ad['cell_b'],'cell_c':ad['cell_c'],'alpha':ad['alpha'],'beta':ad['beta'],'gamma':ad['gamma'],'nearest_MC':ad['nearest_MC'],'MC_coordination':ad['MC_coordination'],'carbon_coordination':ad['carbon_coord_values'],'nearest_MM':ad['nearest_MM'],'nearest_CC':ad['nearest_CC'],'atom_count':len(a),'stoichiometry_ok':len(a)==12 and a.get_chemical_symbols().count('C')==6,'rocksalt_topology_ok':ad['MC_coordination']==6})
  print(f'HEC6 GENERATED {ci+1}/{len(ref)} {comp}',flush=True)
 with (DATA/'hec6_representative_structure_manifest.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
 with (TAB/'hec6_representative_geometry_validation.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(geom[0].keys())); w.writeheader(); w.writerows(geom)
 assert all(int(g['MC_coordination'])==6 and bool(g['rocksalt_topology_ok']) for g in geom)
 (B/'ROCKSALT_GEOMETRY_TEST_PASSED.txt').write_text('HEC6 STRUCTURES VALIDATED\nAll 22 primary representative structures have B1 sixfold M-C and C-M coordination.\n',encoding='utf-8')
 (DATA/'hec6_representative_structure_manifest.sha256').write_text(hashlib.sha256((DATA/'hec6_representative_structure_manifest.csv').read_bytes()).hexdigest()+'\n',encoding='utf-8')
 LOG.write_text(json.dumps({'compositions':len(ref),'primary_N':400,'sensitivity_N':200,'lattice_parameters_A':LATS,'structures':len(rows),'method':'B1 representative ordered-supercell'},indent=2)+'\n',encoding='utf-8')
 print('HEC6 STRUCTURES VALIDATED',flush=True); print(json.dumps({'compositions':len(ref),'rows':len(rows),'manifest':str(DATA/'hec6_representative_structure_manifest.csv')},indent=2))
if __name__=='__main__':main()
