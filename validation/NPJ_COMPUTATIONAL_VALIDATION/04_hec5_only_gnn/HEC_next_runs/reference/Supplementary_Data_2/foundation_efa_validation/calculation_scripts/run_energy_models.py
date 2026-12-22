# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Static zero-shot MACE-MP and CHGNet energies for the HEC7-HEC11 representative ensembles.
"""
from pathlib import Path
import time, json, csv, math
import numpy as np
import pandas as pd
from ase.io import read

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'foundation_efa_validation'/'representative_ensembles'; DATA=OUT/'data'; LOG=OUT/'logs'/'calculation.log'
MAN=DATA/'structure_manifest.csv'; OUTCSV=DATA/'configuration_energies.csv'; OUTPAR=DATA/'configuration_energies.parquet'

def append(msg):
    print(msg,flush=True); LOG.parent.mkdir(parents=True,exist_ok=True); LOG.open('a',encoding='utf-8').write(msg+'\n')

def load_model(name):
    if name=='MACE':
        from mace.calculators import mace_mp
        return mace_mp(model='medium', device='cpu', default_dtype='float32')
    from chgnet.model import CHGNet, CHGNetCalculator
    return CHGNetCalculator(CHGNet.load(), task='e')

def main():
    d=pd.read_csv(MAN)
    if OUTPAR.exists():
        try: d=pd.read_parquet(OUTPAR)
        except Exception: pass
    elif OUTCSV.exists(): d=pd.read_csv(OUTCSV)
    for m in ['MACE','CHGNet']:
        col=m+'_energy_per_atom'; tcol=m+'_total_energy'; err=m+'_error'
        if col not in d.columns: d[col]=np.nan
        if tcol not in d.columns: d[tcol]=np.nan
        if err not in d.columns: d[err]=''
        missing=d[d[col].isna()]
        append(f'{m} START missing={len(missing)} total={len(d)}')
        if len(missing)==0: continue
        calc=load_model(m); t=time.time(); batch_size=32
        if m=='MACE':
            import torch, torch_geometric
            from mace import data as md
            ks=md.KeySpecification(info_keys=calc.info_keys, arrays_keys=calc.arrays_keys)
            model=calc.models[0]
        else:
            from pymatgen.io.ase import AseAtomsAdaptor
            adaptor=AseAtomsAdaptor(); model=calc.model
        items=list(missing.iterrows())
        for b0 in range(0,len(items),batch_size):
            chunk=items[b0:b0+batch_size]
            try:
                atoms_list=[read(ROOT/r.structure_path,format='vasp') for idx,r in chunk]
                if m=='MACE':
                    graphs=[]
                    for atoms in atoms_list:
                        c=md.config_from_atoms(atoms,key_specification=ks,head_name=calc.head)
                        gg=md.AtomicData.from_config(c,z_table=calc.z_table,cutoff=calc.r_max,heads=calc.available_heads)
                        graphs.append(torch_geometric.data.Data(**gg.to_dict()))
                    batch=torch_geometric.data.Batch.from_data_list(graphs).to(calc.device)
                    out=model(batch.to_dict(),compute_stress=False,training=False,compute_edge_forces=False,compute_atomic_stresses=False)
                    vals=out['energy'].detach().cpu().numpy().reshape(-1)
                    for (idx,r),atoms,e in zip(chunk,atoms_list,vals):
                        d.at[idx,tcol]=float(e); d.at[idx,col]=float(e)/len(atoms)
                else:
                    structs=[adaptor.get_structure(at) for at in atoms_list]
                    out=model.predict_structure(structs,task='e',batch_size=batch_size)
                    if isinstance(out,dict): out=[out]
                    for (idx,r),atoms,q in zip(chunk,atoms_list,out):
                        ep=float(np.asarray(q['e'])); d.at[idx,col]=ep; d.at[idx,tcol]=ep*len(atoms)
            except Exception as ex:
                # Retain a per-structure fallback so one malformed graph does
                # not discard an otherwise valid batch.
                for idx,r in chunk:
                    try:
                        atoms=read(ROOT/r.structure_path,format='vasp')
                        if m=='MACE':
                            atoms.calc=calc; e=float(atoms.get_potential_energy()); d.at[idx,tcol]=e; d.at[idx,col]=e/len(atoms)
                        else:
                            q=model.predict_structure([adaptor.get_structure(atoms)],task='e')[0]; ep=float(np.asarray(q['e'])); d.at[idx,col]=ep; d.at[idx,tcol]=ep*len(atoms)
                    except Exception as ex2: d.at[idx,err]=repr(ex2)
            done=min(b0+batch_size,len(items))
            if done%256==0 or done==len(items):
                d.to_csv(OUTCSV,index=False)
                try: d.to_parquet(OUTPAR,index=False)
                except Exception: pass
                append(f'{m} {done}/{len(missing)} elapsed_s={time.time()-t:.1f}')
        d.to_csv(OUTCSV,index=False)
        try: d.to_parquet(OUTPAR,index=False)
        except Exception: pass
        append(f'{m} COMPLETE success={int(d[col].notna().sum())}/{len(d)}')
    append(json.dumps({'rows':len(d),'compositions':int(d.composition.nunique()),'mace_success':int(d.MACE_energy_per_atom.notna().sum()),'chgnet_success':int(d.CHGNet_energy_per_atom.notna().sum())}))

if __name__=='__main__': main()
