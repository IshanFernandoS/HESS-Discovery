# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Build the standardized AFLOW-POCC HEC6 panel by transferring element symbols onto the 541 AFLOW configurations; degeneracies are read from the POSCAR headers.
"""
from __future__ import annotations
import csv, re, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "foundation_efa_validation/new_pocc/hec6_test_CrHfMoNbTaW_standardized"
REF = ROOT / "DFT_Calculations/DFT_calculated_EFA_for_HEC6.csv"
OUT = ROOT / "foundation_efa_validation/new_pocc/hec6_standardized_panel"
FORMULA_RE = re.compile(r"\(([^)]+)\)C6$")
EL_RE = re.compile(r"[A-Z][a-z]?")

def metals(formula):
    m = FORMULA_RE.fullmatch(formula)
    if not m: raise ValueError(formula)
    xs = EL_RE.findall(m.group(1))
    if len(xs) != 6: raise ValueError((formula, xs))
    return xs

def parse_aflow_poscar(text):
    lines = text.splitlines()
    if len(lines) < 8: raise ValueError("short POSCAR")
    scale = lines[1].strip()
    cell = lines[2:5]
    counts = [int(x) for x in lines[5].split()]
    if sum(counts) != 12 or counts[0] != 6: raise ValueError("unexpected atom counts")
    mode_line = lines[6].strip()
    coords = lines[7:19]
    if len(coords) != 12: raise ValueError("unexpected coordinate count")
    return lines[0], scale, cell, coords

def clean_poscar(raw, cat):
    comment, scale, cell, coords = parse_aflow_poscar(raw)
    out = [comment, scale, *cell, "C " + " ".join(cat), "6 " + " ".join(["1"]*6), "Direct"]
    out.extend(" ".join(c.split()[:3]) for c in coords)
    return "\n".join(out) + "\n"

def dg(text):
    m = re.search(r"(?:^|\s)DG\s*=\s*([0-9]+(?:\.[0-9]+)?)", text.splitlines()[0], re.I)
    if not m: raise ValueError("missing AFLOW DG")
    return float(m.group(1))

def main():
    rows0 = list(csv.DictReader(REF.open(encoding="utf-8")))
    srcs = sorted(SRC.rglob("POSCAR"))
    if len(srcs) != 541: raise SystemExit(f"expected 541 AFLOW configs, found {len(srcs)}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows=[]
    for rec in rows0:
        comp = rec["Composition"].strip(); cat = metals(comp)
        label = comp.replace("(", "").replace(")", "").replace("C6", "")
        od = OUT / label; od.mkdir(exist_ok=True)
        for i, sp in enumerate(srcs, 1):
            raw = sp.read_text(encoding="utf-8", errors="replace")
            target = od / f"config_{i:04d}.vasp"
            target.write_text(clean_poscar(raw, cat), encoding="utf-8")
            rows.append({"composition":comp,"configuration_id":sp.parent.name,"structure_path":str(target.relative_to(ROOT)),"degeneracy":dg(raw),"atom_count":12,"source":"new_standardized_aflow_pocc_topology_transfer"})
        (od/"summary.json").write_text(json.dumps({"composition":comp,"n_configurations":541,"degeneracy_sum":sum(float(x["degeneracy"]) for x in rows[-541:]),"source":"new_standardized_aflow_pocc_topology_transfer"},indent=2),encoding="utf-8")
    with (OUT/"manifest.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT/"panel_summary.json").write_text(json.dumps({"n_compositions":len(rows0),"n_configurations":len(rows),"configurations_per_composition":541,"degeneracy_sum_per_composition":sum(float(x["degeneracy"]) for x in rows[:541]),"protocol":"new_standardized_aflow_pocc_topology_transfer"},indent=2),encoding="utf-8")
    print(json.dumps({"n_compositions":len(rows0),"n_configurations":len(rows),"configs_per_composition":541},indent=2))

if __name__ == "__main__": main()
