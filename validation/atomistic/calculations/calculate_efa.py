# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Degeneracy-weighted EFA from a configuration-level energy table (missing degeneracies raise an error).
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import pandas as pd

def efa(group):
    if group["degeneracy"].isna().any() or (group["degeneracy"] <= 0).any():
        raise ValueError("missing or non-positive degeneracy")
    if group["energy_per_atom_eV"].isna().any():
        raise ValueError("missing energy per atom")
    g=group["degeneracy"].astype(float).to_numpy(); h=group["energy_per_atom_eV"].astype(float).to_numpy()
    if len(h)<2 or not all(math.isfinite(x) for x in h): raise ValueError("invalid energy vector")
    hb=float((g*h).sum()/g.sum())
    denom=float(g.sum()-1)
    if denom <= 0: raise ValueError("sum degeneracy must exceed one")
    sigma=float(math.sqrt((g*(h-hb)**2).sum()/denom))
    return hb,sigma,(1.0/sigma if sigma>0 else float("inf"))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("table", type=Path); ap.add_argument("--output", type=Path, default=Path("efa_results.csv")); args=ap.parse_args()
    df=pd.read_csv(args.table)
    required={"composition","configuration_id","degeneracy","atom_count"}
    missing=required-set(df.columns)
    if missing:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"status":"blocked","reason":f"Missing columns: {sorted(missing)}"}]).to_csv(args.output,index=False)
        print(json.dumps({"status":"blocked","reason":f"Missing columns: {sorted(missing)}"},indent=2)); return
    if "energy_per_atom_eV" not in df and "total_energy_eV" not in df:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"status":"blocked","reason":"Need energy_per_atom_eV or total_energy_eV"}]).to_csv(args.output,index=False)
        print(json.dumps({"status":"blocked","reason":"Need energy_per_atom_eV or total_energy_eV"},indent=2)); return
    if "energy_per_atom_eV" not in df:
        df["energy_per_atom_eV"]=df["total_energy_eV"]/df["atom_count"]
    out=[]; centred=[]
    for comp,g in df.groupby("composition", sort=True):
        try: hb,s,e=efa(g)
        except Exception as exc:
            out.append({"composition":comp,"n_configurations":len(g),"H_bar_eV_per_atom":None,"sigma_eV_per_atom":None,"EFA_per_eV":None,"status":"blocked","reason":str(exc)}); continue
        out.append({"composition":comp,"n_configurations":len(g),"H_bar_eV_per_atom":hb,"sigma_eV_per_atom":s,"EFA_per_eV":e,"status":"ok","reason":""})
        for _,r in g.iterrows():
            centred.append({"composition":comp,"configuration_id":r["configuration_id"],"degeneracy":r["degeneracy"],"energy_per_atom_eV":r["energy_per_atom_eV"],"deltaH_eV_per_atom":r["energy_per_atom_eV"]-hb})
    args.output.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(out).to_csv(args.output,index=False)
    pd.DataFrame(centred).to_csv(args.output.with_name(args.output.stem+"_centered.csv"),index=False)
    print(json.dumps({"compositions":len(out),"ok":sum(x["status"]=="ok" for x in out),"blocked":sum(x["status"]!="ok" for x in out)},indent=2))
if __name__=="__main__": main()
