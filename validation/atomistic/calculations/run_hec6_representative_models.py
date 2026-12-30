# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Static zero-shot MACE-MP and CHGNet energies for the HEC6 representative ensembles.
"""
from pathlib import Path
import time, json, numpy as np, pandas as pd
from ase.io import read
ROOT=Path(__file__).resolve().parents[2]; B=ROOT/'foundation_efa_validation'/'representative_ensembles'/'hec6_representative_benchmark'; DATA=B/'data'; LOG=B/'logs'/'hec6_representative_benchmark.log'; MAN=DATA/'hec6_representative_structure_manifest.csv'; CSV=DATA/'hec6_representative_configuration_energies.csv'; PAR=DATA/'hec6_representative_configuration_energies.parquet'
def log(s): print(s,flush=True); LOG.open('a',encoding='utf-8').write(s+'\n')
def main():
 LOG.parent.mkdir(parents=True, exist_ok=True)
 if not (B/'ROCKSALT_GEOMETRY_TEST_PASSED.txt').exists(): raise RuntimeError('geometry gate missing')
 d=pd.read_parquet(PAR) if PAR.exists() else (pd.read_csv(CSV) if CSV.exists() else pd.read_csv(MAN))
 for m in ['MACE','CHGNet']:
  col=m+'_energy_per_atom'; tcol=m+'_total_energy'; err=m+'_error';
  if col not in d:d[col]=np.nan
  if tcol not in d:d[tcol]=np.nan
  if err not in d:d[err]=''
  miss=d[d[col].isna()]; log(f'{m} START missing={len(miss)} total={len(d)}')
  if len(miss)==0: continue
  if m=='MACE':
   import torch, torch_geometric; from mace.calculators import mace_mp; from mace import data as md
   calc=mace_mp(model='medium',device='cpu',default_dtype='float32'); model=calc.models[0]; ks=md.KeySpecification(info_keys=calc.info_keys,arrays_keys=calc.arrays_keys); bs=64
  else:
   from chgnet.model import CHGNet; from pymatgen.io.ase import AseAtomsAdaptor
   model=CHGNet.load(); ad=AseAtomsAdaptor(); bs=128
  items=list(miss.iterrows()); t=time.time()
  for b0 in range(0,len(items),bs):
   chunk=items[b0:b0+bs]
   try:
    ats=[read(ROOT/r.structure_path,format='vasp') for i,r in chunk]
    if m=='MACE':
     graphs=[]
     for a in ats:
      c=md.config_from_atoms(a,key_specification=ks,head_name=calc.head); gg=md.AtomicData.from_config(c,z_table=calc.z_table,cutoff=calc.r_max,heads=calc.available_heads); graphs.append(torch_geometric.data.Data(**gg.to_dict()))
     batch=torch_geometric.data.Batch.from_data_list(graphs).to(calc.device); out=model(batch.to_dict(),compute_stress=False,training=False,compute_edge_forces=False,compute_atomic_stresses=False); vals=out['energy'].detach().cpu().numpy().reshape(-1)
     for (idx,r),a,e in zip(chunk,ats,vals): d.at[idx,tcol]=float(e); d.at[idx,col]=float(e)/len(a)
    else:
     structs=[ad.get_structure(a) for a in ats]; out=model.predict_structure(structs,task='e',batch_size=bs); out=out if isinstance(out,list) else [out]
     for (idx,r),a,q in zip(chunk,ats,out): ep=float(np.asarray(q['e'])); d.at[idx,col]=ep; d.at[idx,tcol]=ep*len(a)
   except Exception:
    for idx,r in chunk:
     try:
      a=read(ROOT/r.structure_path,format='vasp')
      if m=='MACE': a.calc=calc; e=float(a.get_potential_energy()); d.at[idx,tcol]=e; d.at[idx,col]=e/len(a)
      else: q=model.predict_structure([ad.get_structure(a)],task='e')[0]; ep=float(np.asarray(q['e'])); d.at[idx,col]=ep; d.at[idx,tcol]=ep*len(a)
     except Exception as ex: d.at[idx,err]=repr(ex)
   done=min(b0+bs,len(items))
   if done%256==0 or done==len(items):
    d.to_csv(CSV,index=False)
    try:d.to_parquet(PAR,index=False)
    except Exception:pass
    log(f'{m} {done}/{len(items)} elapsed_s={time.time()-t:.1f}')
  d.to_csv(CSV,index=False)
  try:d.to_parquet(PAR,index=False)
  except Exception:pass
  log(f'{m} COMPLETE success={int(d[col].notna().sum())}/{len(d)}')
 print(json.dumps({'rows':len(d),'mace_success':int(d.MACE_energy_per_atom.notna().sum()),'chgnet_success':int(d.CHGNet_energy_per_atom.notna().sum())}))
if __name__=='__main__':main()
