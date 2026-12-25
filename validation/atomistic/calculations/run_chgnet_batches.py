# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Batched CHGNet inference for the HEC7-HEC11 representative ensembles.
"""
from pathlib import Path
import time, json, numpy as np, pandas as pd
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'foundation_efa_validation'/'representative_ensembles'; DATA=OUT/'data'; LOG=OUT/'logs'/'calculation.log'
def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    d=pd.read_csv(DATA/'configuration_energies.csv');
    if 'CHGNet_energy_per_atom' not in d: d['CHGNet_energy_per_atom']=np.nan
    d['CHGNet_total_energy']=d.get('CHGNet_total_energy',np.nan); d['CHGNet_error']=d.get('CHGNet_error','')
    miss=d[d.CHGNet_energy_per_atom.isna()];
    if len(miss)==0: print('CHGNet already complete'); return
    from chgnet.model import CHGNet
    model=CHGNet.load(); ad=AseAtomsAdaptor(); t=time.time(); bs=128
    items=list(miss.iterrows())
    for b0 in range(0,len(items),bs):
        chunk=items[b0:b0+bs]
        try:
            ats=[read(ROOT/r.structure_path,format='vasp') for i,r in chunk]; structs=[ad.get_structure(a) for a in ats]; out=model.predict_structure(structs,task='e',batch_size=bs); out=out if isinstance(out,list) else [out]
            for (idx,r),a,q in zip(chunk,ats,out):
                ep=float(np.asarray(q['e'])); d.at[idx,'CHGNet_energy_per_atom']=ep; d.at[idx,'CHGNet_total_energy']=ep*len(a)
        except Exception as ex:
            for idx,r in chunk:
                try:
                    a=read(ROOT/r.structure_path,format='vasp'); q=model.predict_structure([ad.get_structure(a)],task='e')[0]; ep=float(np.asarray(q['e'])); d.at[idx,'CHGNet_energy_per_atom']=ep; d.at[idx,'CHGNet_total_energy']=ep*len(a)
                except Exception as ex2: d.at[idx,'CHGNet_error']=repr(ex2)
        if (b0+len(chunk))%512==0 or b0+len(chunk)==len(items):
            d.to_csv(DATA/'configuration_energies.csv',index=False)
            try:d.to_parquet(DATA/'configuration_energies.parquet',index=False)
            except Exception:pass
            msg=f'CHGNet {b0+len(chunk)}/{len(items)} elapsed_s={time.time()-t:.1f}'; print(msg,flush=True); LOG.open('a',encoding='utf-8').write(msg+'\n')
    d.to_csv(DATA/'configuration_energies.csv',index=False)
    try:d.to_parquet(DATA/'configuration_energies.parquet',index=False)
    except Exception:pass
    print('CHGNet COMPLETE',int(d.CHGNet_energy_per_atom.notna().sum()),'/',len(d))
if __name__=='__main__':main()
