# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Parallel batched MACE-MP inference for the HEC7-HEC11 representative ensembles.
"""
from pathlib import Path
import multiprocessing as mp, os, time, json
import pandas as pd, numpy as np
from ase.io import read
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'foundation_efa_validation'/'representative_ensembles'; DATA=OUT/'data'; LOG=OUT/'logs'/'calculation.log'; PART=OUT/'mace_parts'; PART.mkdir(parents=True,exist_ok=True)

def worker(wid, items, part):
    import torch, torch_geometric
    torch.set_num_threads(2)
    from mace.calculators import mace_mp
    from mace import data as md
    calc=mace_mp(model='medium',device='cpu',default_dtype='float32'); model=calc.models[0]
    ks=md.KeySpecification(info_keys=calc.info_keys, arrays_keys=calc.arrays_keys)
    out=[]; t=time.time()
    for b0 in range(0,len(items),32):
        chunk=items[b0:b0+32]
        try:
            ats=[read(ROOT/x[1],format='vasp') for x in chunk]; graphs=[]
            for a in ats:
                c=md.config_from_atoms(a,key_specification=ks,head_name=calc.head); gg=md.AtomicData.from_config(c,z_table=calc.z_table,cutoff=calc.r_max,heads=calc.available_heads); graphs.append(torch_geometric.data.Data(**gg.to_dict()))
            batch=torch_geometric.data.Batch.from_data_list(graphs).to(calc.device); q=model(batch.to_dict(),compute_stress=False,training=False,compute_edge_forces=False,compute_atomic_stresses=False); vals=q['energy'].detach().cpu().numpy().reshape(-1)
            for x,a,e in zip(chunk,ats,vals): out.append({'index':x[0],'MACE_total_energy':float(e),'MACE_energy_per_atom':float(e)/len(a),'MACE_error':''})
        except Exception:
            for x in chunk:
                try:
                    a=read(ROOT/x[1],format='vasp'); a.calc=calc; e=float(a.get_potential_energy()); out.append({'index':x[0],'MACE_total_energy':e,'MACE_energy_per_atom':e/len(a),'MACE_error':''})
                except Exception as ex: out.append({'index':x[0],'MACE_total_energy':np.nan,'MACE_energy_per_atom':np.nan,'MACE_error':repr(ex)})
        if (b0+len(chunk))%256==0 or b0+len(chunk)==len(items): print(f'worker={wid} done={b0+len(chunk)}/{len(items)}',flush=True)
    pd.DataFrame(out).to_csv(part,index=False); print(f'worker={wid} complete rows={len(out)} elapsed_s={time.time()-t:.1f}',flush=True)

def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    base=pd.read_csv(DATA/'configuration_energies.csv') if (DATA/'configuration_energies.csv').exists() else pd.read_csv(DATA/'structure_manifest.csv')
    if 'MACE_energy_per_atom' not in base: base['MACE_energy_per_atom']=np.nan
    missing=[(int(i),p) for i,p in zip(base.index[base.MACE_energy_per_atom.isna()],base.loc[base.MACE_energy_per_atom.isna(),'structure_path'])]
    if not missing: print('MACE already complete'); return
    nw=min(4, max(1, os.cpu_count()//3)); chunks=[missing[i::nw] for i in range(nw)]
    ctx=mp.get_context('spawn'); jobs=[]
    for w,ch in enumerate(chunks):
        part=PART/f'part_{w}.csv'; jobs.append(ctx.Process(target=worker,args=(w,ch,part))); jobs[-1].start()
    for p in jobs: p.join()
    if any(p.exitcode for p in jobs): raise RuntimeError(f'worker failures {[p.exitcode for p in jobs]}')
    updates=pd.concat([pd.read_csv(PART/f'part_{w}.csv') for w in range(nw)],ignore_index=True)
    for c in ['MACE_total_energy','MACE_energy_per_atom','MACE_error']: base[c]=base.get(c,np.nan if c!='MACE_error' else '')
    base.loc[updates['index'],['MACE_total_energy','MACE_energy_per_atom','MACE_error']]=updates.set_index('index')[['MACE_total_energy','MACE_energy_per_atom','MACE_error']]
    base.to_csv(DATA/'configuration_energies.csv',index=False)
    try: base.to_parquet(DATA/'configuration_energies.parquet',index=False)
    except Exception: pass
    summary={'rows':len(base),'mace_success':int(base.MACE_energy_per_atom.notna().sum()),'missing':int(base.MACE_energy_per_atom.isna().sum()),'workers':nw}
    LOG.open('a',encoding='utf-8').write(json.dumps(summary)+'\n'); print(summary)
if __name__=='__main__': main()
