# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Static zero-shot MACE-MP and CHGNet energies for the standardized AFLOW-POCC HEC6 configurations.
"""
from __future__ import annotations
import argparse, csv, json, platform, sys, time, traceback
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]

def load_calc(model):
    if model == 'mace':
        from mace.calculators import mace_mp
        return mace_mp(model='medium', device='cpu', default_dtype='float32'), 'MACE-MP medium (mace-torch 0.3.16; downloaded 2023-12-03 checkpoint)'
    if model == 'chgnet':
        from chgnet.model import CHGNet, CHGNetCalculator
        m=CHGNet.load(); return CHGNetCalculator(m, task='e'), 'CHGNet 0.4.2 (bundled CHGNet v0.3.0 checkpoint)'
    raise ValueError(model)

def efa(vals, gs):
    vals=np.asarray(vals,float); gs=np.asarray(gs,float); hb=np.sum(gs*vals)/np.sum(gs)
    den=np.sum(gs)-1
    if den<=0: return hb, np.nan, np.nan
    sig=float(np.sqrt(np.sum(gs*(vals-hb)**2)/den)); return float(hb),sig,float(1/sig) if sig>0 else np.inf

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',type=Path,required=True); ap.add_argument('--model',choices=['mace','chgnet'],required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--summary',type=Path,required=True); ap.add_argument('--log',type=Path,required=True); ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True); a.summary.parent.mkdir(parents=True,exist_ok=True); a.log.parent.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader(a.manifest.open(encoding='utf-8'))); existing={}
    if a.output.exists():
        with a.output.open(encoding='utf-8') as f:
            existing={(r['composition'],r['configuration_id']):r for r in csv.DictReader(f)}
    todo=[r for r in rows if (r['composition'],r['configuration_id']) not in existing]
    if a.limit: todo=todo[:a.limit]
    calc, model_label=load_calc(a.model)
    from ase.io import read
    t0=time.time(); failed=[]
    for j,r in enumerate(todo,1):
        try:
            p=ROOT/r['structure_path']; at=read(p,format='vasp'); at.calc=calc; e=float(at.get_potential_energy()); n=len(at)
            if n!=int(r['atom_count']) or not np.isfinite(e): raise ValueError(f'atom_count={n}, energy={e}')
            rr=dict(r); rr.update({'model':a.model,'model_label':model_label,'total_energy_eV':e,'energy_per_atom_eV':e/n,'status':'ok','error':''}); existing[(r['composition'],r['configuration_id'])]=rr
        except Exception as ex:
            rr=dict(r); rr.update({'model':a.model,'model_label':model_label,'total_energy_eV':'','energy_per_atom_eV':'','status':'failed','error':repr(ex)}); existing[(r['composition'],r['configuration_id'])]=rr; failed.append(rr)
        if j%25==0 or j==len(todo):
            ordered=[existing[k] for k in [(x['composition'],x['configuration_id']) for x in rows] if k in existing]
            fields=list(ordered[0]) if ordered else list(rows[0])+['model','model_label','total_energy_eV','energy_per_atom_eV','status','error']
            with a.output.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(ordered)
            with a.log.open('a',encoding='utf-8') as f: f.write(f'{a.model} {j}/{len(todo)} elapsed_s={time.time()-t0:.1f} failed={len(failed)}\n')
    ordered=[existing[k] for k in [(x['composition'],x['configuration_id']) for x in rows] if k in existing]
    fields=list(ordered[0]) if ordered else list(rows[0])+['model','model_label','total_energy_eV','energy_per_atom_eV','status','error']
    with a.output.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(ordered)
    sums=[]
    for comp in sorted({r['composition'] for r in rows}):
        rr=[r for r in ordered if r['composition']==comp and r.get('status')=='ok']
        if rr:
            es=[float(r['energy_per_atom_eV']) for r in rr]; gs=[float(r['degeneracy']) for r in rr]; hb,sig,e=efa(es,gs); sums.append({'composition':comp,'model':a.model,'n_configurations':len(rr),'degeneracy_sum':sum(gs),'Hbar_eV_per_atom':hb,'sigma_eV_per_atom':sig,'EFA':e,'status':'ok' if len(rr)==541 else 'incomplete'})
    a.summary.write_text(json.dumps({'model':a.model,'model_label':model_label,'python':sys.version,'platform':platform.platform(),'n_input_rows':len(rows),'n_energy_rows':len(ordered),'n_failed':len(failed),'summaries':sums},indent=2),encoding='utf-8')
    print(json.dumps({'model':a.model,'rows':len(ordered),'failed':len(failed),'summaries':len(sums)},indent=2))

if __name__=='__main__': main()
