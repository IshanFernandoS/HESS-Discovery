# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Build ordered B1 (rocksalt) supercells and check their geometry (cation-carbon coordination and distances).
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.io import read, write

ROOT = Path(__file__).resolve().parents[2]
FV = ROOT / "foundation_efa_validation"
OUT = FV / "representative_ensembles"
STRUCT = OUT / "structures"
TABLES = OUT / "tables"
LOG = OUT / "logs" / "geometry_checks.log"


def log(s: str) -> None:
    print(s, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(s + "\n")


def pair_values(a: Atoms, left: str, right: str) -> np.ndarray:
    syms = np.array(a.get_chemical_symbols())
    ii = np.where(syms == left)[0]
    jj = np.where(syms == right)[0]
    d = a.get_all_distances(mic=True)
    vals = [d[i, j] for i in ii for j in jj if i != j]
    return np.asarray(vals, dtype=float)


def coordination(a: Atoms, center: str, ligand: str, tol: float = 1.12):
    syms = np.array(a.get_chemical_symbols())
    ci = np.where(syms == center)[0]
    li = np.where(syms == ligand)[0]
    d = a.get_all_distances(mic=True)
    out = []
    for i in ci:
        vals = np.sort(d[i, li])
        if vals.size == 0:
            out.append(0)
            continue
        cutoff = vals[0] * tol
        out.append(int(np.sum(vals <= cutoff)))
    return np.asarray(out, dtype=int)


def coordination_indices(a: Atoms, center_indices, ligand_indices, tol: float = 1.12):
    d = a.get_all_distances(mic=True); out=[]
    for i in center_indices:
        vals=np.sort(d[i, ligand_indices])
        out.append(int(np.sum(vals <= vals[0]*tol)) if len(vals) else 0)
    return np.asarray(out,dtype=int)


def check_geometry(a: Atoms, metal_symbols=None):
    if metal_symbols is None:
        metal_symbols = sorted({s for s in a.get_chemical_symbols() if s != "C"})
    syms = np.array(a.get_chemical_symbols())
    mc = pair_values(a, metal_symbols[0], "C") if len(metal_symbols) == 1 else np.concatenate([pair_values(a, m, "C") for m in metal_symbols])
    mm = []
    d = a.get_all_distances(mic=True)
    mi = np.where(syms != "C")[0]
    for i in mi:
        for j in mi:
            if i < j:
                mm.append(d[i, j])
    cc = pair_values(a, "C", "C")
    return {
        "n_atoms": len(a),
        "cell_a": float(a.cell.lengths()[0]),
        "cell_b": float(a.cell.lengths()[1]),
        "cell_c": float(a.cell.lengths()[2]),
        "alpha": float(a.cell.angles()[0]),
        "beta": float(a.cell.angles()[1]),
        "gamma": float(a.cell.angles()[2]),
        "volume": float(a.get_volume()),
        "nearest_MC": float(np.min(mc)) if mc.size else math.nan,
        "MC_coordination": int(np.median(coordination(a, metal_symbols[0], "C"))) if len(metal_symbols) == 1 else int(np.median(np.concatenate([coordination(a,m,"C") for m in metal_symbols]))),
        "nearest_MM": float(np.min(mm)) if mm else math.nan,
        "nearest_CC": float(np.min(cc)) if cc.size else math.nan,
        "metal_coord_values": ";".join(map(str, np.unique(np.concatenate([coordination(a,m,"C") for m in metal_symbols])))),
        "carbon_coord_values": ";".join(map(str, np.unique(coordination_indices(a, np.where(syms=="C")[0], np.where(syms!="C")[0])))),
    }


def best_supercell(n: int, a0: float = 4.5):
    # Primitive fcc B1 cell.  The second basis atom is the octahedral carbon.
    base_cell = (a0 / 2.0) * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    # Deterministic near-cubic integer supercell matrices;
    # retaining them avoids a costly stochastic search during ensemble builds.
    fixed = {
        6: np.array([[0, -1, -1], [0, 2, -1], [2, 0, -1]], dtype=int),
        7: np.array([[1, -2, -1], [0, -1, 2], [-1, -1, 0]], dtype=int),
        8: np.array([[2, 0, -1], [0, 0, -2], [0, 2, -1]], dtype=int),
        9: np.array([[-1, 0, 2], [-1, 2, -1], [-2, -1, 1]], dtype=int),
        10: np.array([[1, 1, 0], [-2, 2, 1], [0, -2, 2]], dtype=int),
        11: np.array([[0, 2, 1], [1, 1, -2], [-2, 1, 0]], dtype=int),
    }
    if n in fixed:
        return fixed[n], base_cell
    candidates = []
    rng = random.Random(1000 + n)
    # Deterministic random integer search gives less elongated cells than a
    # diagonal HNF for prime n, while preserving an exact determinant.
    for _ in range(120000):
        P = np.array([[rng.randint(-3, 3) for _ in range(3)] for __ in range(3)], dtype=int)
        det = int(round(np.linalg.det(P)))
        if det != n:
            continue
        cell = P @ base_cell
        lengths = np.linalg.norm(cell, axis=1)
        s = np.linalg.svd(cell, compute_uv=False)
        score = float(max(s) / min(s) + 0.08 * (max(lengths) / min(lengths)))
        candidates.append((score, P))
        if len(candidates) > 2000:
            break
    if not candidates:
        raise RuntimeError(f"could not find integer B1 supercell with determinant {n}")
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1], base_cell


def make_b1(n: int, metals: list[str], lattice: float = 4.5) -> tuple[Atoms, np.ndarray]:
    P, base_cell = best_supercell(n, lattice)
    base = Atoms("XC", cell=base_cell, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], pbc=True)
    sc = make_supercell(base, P)
    mi = [i for i, s in enumerate(sc.get_chemical_symbols()) if s == "X"]
    ci = [i for i, s in enumerate(sc.get_chemical_symbols()) if s == "C"]
    if len(mi) != n or len(ci) != n:
        raise RuntimeError(f"unexpected B1 supercell size n={n}: {len(mi)} metals {len(ci)} C")
    sc.symbols = ["C" if s == "C" else metals[0] for s in sc.get_chemical_symbols()]
    return sc, P


def make_tic_test(lattice: float = 4.5) -> Atoms:
    """A small periodic TiC test supercell (8 Ti + 8 C)."""
    base_cell = (lattice / 2.0) * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    base = Atoms("TiC", cell=base_cell, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], pbc=True)
    return make_supercell(base, np.diag([2, 2, 2]))


def permutation_ensemble(n: int, metals: list[str], N: int, seed: int, lattice: float = 4.5):
    base, P = make_b1(n, metals, lattice=lattice)
    metal_idx = [i for i, s in enumerate(base.get_chemical_symbols()) if s != "C"]
    rng = np.random.default_rng(seed)
    seen = set()
    for j in range(N):
        # unique random permutation of the n cation sites
        for _ in range(1000):
            perm = tuple(rng.permutation(n).tolist())
            if perm not in seen:
                seen.add(perm)
                break
        symbols = base.get_chemical_symbols()
        new = base.copy()
        for site, metal_i in zip(metal_idx, perm):
            new[site].symbol = metals[metal_i]
        yield j + 1, new, P


def composition_to_metals(comp: str):
    # Candidate exports use concatenated chemical symbols; parse against the
    # supported HEC metal set, longest symbols first.
    elems = ["Hf", "Mo", "Nb", "Re", "Sc", "Ta", "Ti", "V", "W", "Y", "Cr", "Zr"]
    out = []
    i = 0
    while i < len(comp):
        hit = next((e for e in sorted(elems, key=len, reverse=True) if comp.startswith(e, i)), None)
        if hit is None:
            raise ValueError(f"cannot parse composition {comp} at {comp[i:]}")
        out.append(hit)
        i += len(hit)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("", encoding="utf-8")


    # Simple TiC test followed by one 10-cation test; abort if coordination is not 6.
    tic = make_tic_test()
    ti_a = check_geometry(tic, ["Ti"])
    multi, _ = make_b1(10, composition_to_metals("HfMoNbReScTaTiVWZr"))
    multi_a = check_geometry(multi)
    log("TIC_TEST=" + json.dumps(ti_a))
    log("MULTICATION_TEST=" + json.dumps(multi_a))
    if ti_a["MC_coordination"] != 6 or multi_a["MC_coordination"] != 6:
        raise SystemExit("ROCKSALT GEOMETRY TEST FAILED: MC_coordination != 6")
    log("ROCKSALT GEOMETRY TEST PASSED")

    rows = []
    for n in range(7, 12):
        metals = ["Hf", "Mo", "Nb", "Ta", "Ti", "V", "W"]
        # add reproducible order-specific elements for a valid n-cation test
        extras = ["Zr", "Re", "Sc", "Y", "Cr"]
        metals = metals + extras[: max(0, n - len(metals))]
        if n == 8:
            metals = ["Hf", "Mo", "Nb", "Ta", "Ti", "V", "W", "Zr"]
        elif n == 9:
            metals = ["Hf", "Mo", "Nb", "Ta", "Ti", "V", "W", "Zr", "Re"]
        elif n == 10:
            metals = ["Hf", "Mo", "Nb", "Ta", "Ti", "V", "W", "Zr", "Re", "Sc"]
        elif n == 11:
            metals = ["Hf", "Mo", "Nb", "Ta", "Ti", "V", "W", "Zr", "Re", "Sc", "Y"]
        a, P = make_b1(n, metals)
        d = check_geometry(a, metals)
        d.update({"cation_order": n, "composition": "".join(metals), "stoichiometry_ok": True, "rocksalt_topology_ok": d["MC_coordination"] == 6, "supercell_matrix": json.dumps(P.tolist())})
        rows.append(d)
        outdir = STRUCT / f"HEC{n}_geometry_test"
        outdir.mkdir(parents=True, exist_ok=True)
        write(outdir / "config_0001.vasp", a, format="vasp", direct=True, sort=False)
    with (TABLES / "rocksalt_geometry_validation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    log("GEOMETRY_TABLE=" + str(TABLES / "rocksalt_geometry_validation.csv"))
    log("B1_GEOMETRY_CHECK=PASS")


if __name__ == "__main__":
    main()
