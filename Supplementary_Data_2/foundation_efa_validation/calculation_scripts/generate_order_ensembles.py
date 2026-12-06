# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Generate the representative B1 ensembles (200 ordered supercells per composition, a = 4.5 A, seed 42) for the HEC7-HEC11 sets.
"""
from __future__ import annotations

import csv, hashlib, json, shutil
from pathlib import Path
import numpy as np
from ase.io import write
from b1_structures import OUT, STRUCT, make_b1, permutation_ensemble, composition_to_metals

ROOT = Path(__file__).resolve().parents[2]
FV = ROOT / "foundation_efa_validation"
ORDER = FV / "order_specific_validation"
DATA = OUT / "data"
MAN = DATA / "structure_manifest.csv"
N = 200
SEED = 42


def parse_comp(s: str) -> list[str]:
    body = s.split(")C", 1)[0].lstrip("(")
    return composition_to_metals(body)


def main():
    OUT.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in range(7, 12):
        src = ORDER / "data" / f"hec{n}_validation_set.csv"
        if not src.exists():
            raise FileNotFoundError(src)
        with src.open(newline="", encoding="utf-8") as f:
            selected = list(csv.DictReader(f))
        for r_i, r in enumerate(selected):
            comp = r["composition"]
            metals = parse_comp(comp)
            if len(metals) != n:
                raise ValueError(f"{comp}: parsed {len(metals)} metals, expected {n}")
            comp_dir = STRUCT / f"HEC{n}" / comp.replace("(", "").replace(")", "")
            comp_dir.mkdir(parents=True, exist_ok=True)
            # Construct one cell to determine its fixed supercell matrix and
            # lattice. Every configuration for this composition uses it.
            first = next(permutation_ensemble(n, metals, 1, SEED + 1000*n + r_i), None)
            if first is None: raise RuntimeError(comp)
            _, first_atoms, P = first
            cell_lengths = first_atoms.cell.lengths()
            for j, atoms, _ in permutation_ensemble(n, metals, N, SEED + 1000*n + r_i):
                fn = comp_dir / f"config_{j:04d}.vasp"
                write(fn, atoms, format="vasp", direct=True, sort=False)
                rows.append({
                    "composition": comp, "cation_order": n, "configuration_id": f"rep_{j:04d}",
                    "ensemble_type": "representative_b1_ordered_supercell", "ensemble_N": N,
                    "sampling_weight": 1.0, "generation_method": "deterministic_seed42_b1_primitive_supercell_permutation",
                    "structure_path": str(fn.relative_to(ROOT)), "atom_count": len(atoms),
                    "lattice_parameter_A": 4.5, "cell_a_A": float(cell_lengths[0]), "cell_b_A": float(cell_lengths[1]), "cell_c_A": float(cell_lengths[2]),
                    "AFLOW_degeneracy_if_applicable": "", "degeneracy_kind": "uniform_representative_weight",
                    "sampling_seed": SEED + 1000*n + r_i, "sampling_index": j,
                })
        print(f"HEC{n} structures complete", flush=True)
    fields = list(rows[0].keys())
    with MAN.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    (DATA / "structure_manifest.sha256").write_text(hashlib.sha256(MAN.read_bytes()).hexdigest()+"\n", encoding="utf-8")
    (OUT / "logs" / "calculation.log").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / "calculation.log").write_text(json.dumps({"structures": len(rows), "compositions": len(set(r["composition"] for r in rows)), "N_per_composition": N, "method": "B1 primitive rocksalt representative ordered supercells", "lattice_parameter_A": 4.5}, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "compositions": len(set(r["composition"] for r in rows)), "manifest": str(MAN)}, indent=2))

if __name__ == "__main__": main()
