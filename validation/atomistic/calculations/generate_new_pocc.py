# Calculation record: generates the structures or energies in this archive.
# Requires ase, mace-torch 0.3.16 and chgnet 0.4.2 with the model releases in
# model_resources.json. Paths follow this archive layout.
"""Generate a standardized AFLOW-POCC ensemble (rocksalt AB_cF8_225_a_b; metals share the cation sublattice at 1/n each).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ELEMENT_RE = re.compile(r"[A-Z][a-z]?")


def parse_metals(composition: str) -> list[str]:
    m = re.search(r"\(([^)]+)\)C\d+$", composition)
    if not m:
        raise ValueError(f"Unsupported composition formula: {composition}")
    metals = ELEMENT_RE.findall(m.group(1))
    if len(metals) < 2 or "C" in metals:
        raise ValueError(f"Could not parse cation list: {composition}")
    return metals


def pocc_command(aflow: Path, metals: list[str]) -> list[str]:
    n = len(metals)
    frac = f"{1.0/n:.8f}".rstrip("0").rstrip(".")
    proto = "AB_cF8_225_a_b.AB:C:" + ":".join(metals)
    pocc = "P0-1xA_P1-" + "-".join(f"{frac}x{chr(ord('B')+i)}" for i in range(n))
    return [str(aflow), f"--aflow_proto={proto}", "--params=-1", f"--pocc_params={pocc}", "--generate_aflowin_only"]


def run(cmd: list[str], cwd: Path, log: Path) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    with log.open("a", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n" + p.stdout + "\n")
    return p


def parse_dg(poscar: Path) -> float | None:
    line = poscar.read_text(encoding="utf-8", errors="replace").splitlines()[0] if poscar.exists() else ""
    m = re.search(r"(?:^|\s)DG\s*=\s*([0-9]+(?:\.[0-9]+)?)", line, flags=re.I)
    return float(m.group(1)) if m else None


def atom_count(poscar: Path) -> int | None:
    lines = poscar.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 8:
        return None
    # VASP5 has element names followed by counts; VASP4 has counts directly.
    for idx in (5, 6):
        if idx < len(lines):
            vals = lines[idx].split()
            try:
                nums = [int(x) for x in vals]
                if nums and sum(nums) > 0:
                    return sum(nums)
            except ValueError:
                pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--composition", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--aflow", type=Path, help="AFLOW executable (default: aflow on PATH)")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    executable = str(args.aflow.resolve()) if args.aflow else shutil.which("aflow")
    if not executable or not Path(executable).is_file():
        ap.error("Install AFLOW on PATH or supply its executable with --aflow.")
    aflow = Path(executable)
    out = args.output.resolve()
    if args.clean and out.exists():
        raise SystemExit("Refusing --clean: generated output is immutable once created")
    out.mkdir(parents=True, exist_ok=True)
    log = out / "generation.log"
    metals = parse_metals(args.composition)
    p = run(pocc_command(aflow, metals), out, log)
    if p.returncode != 0:
        raise SystemExit(f"AFLOW prototype generation failed; see {log}")
    # AFLOW 4 writes the prototype aflow.in below AFLOWDATA.  The documented
    # second stage must be pointed at each generated aflow.in directory with
    # -D; running --run in the parent directory does not materialize POCC runs.
    prototype_dirs = sorted({
        p.parent for p in out.rglob("aflow.in")
        if not any(part.startswith("ARUN.POCC_") for part in p.parts)
    })
    for proto_dir in prototype_dirs:
        p = run([str(aflow), "--run", "--generate_aflowin_only", f"-D={proto_dir}"], proto_dir, log)
        if p.returncode != 0:
            raise SystemExit(f"AFLOW --run failed for {proto_dir}; see {log}")
    dirs = sorted(out.rglob("ARUN.POCC_*"))
    if not dirs:
        raise SystemExit("AFLOW returned no ARUN.POCC_* configurations")
    rows = []
    for d in dirs:
        p = run([str(aflow), "--xposcar", "aflow.in"], d, log)
        if p.returncode != 0 or not p.stdout.strip():
            raise SystemExit(f"POSCAR conversion failed for {d}")
        (d / "POSCAR").write_text(p.stdout, encoding="utf-8")
        dg = parse_dg(d / "POSCAR")
        nat = atom_count(d / "POSCAR")
        if dg is None or nat is None:
            raise SystemExit(f"Missing AFLOW degeneracy or atom count for {d}; no fallback is allowed")
        rows.append({
            "composition": args.composition,
            "configuration_id": d.name,
            "structure_path": str((d / "POSCAR").relative_to(ROOT)),
            "degeneracy": dg,
            "atom_count": nat,
            "source": "new_standardized_aflow_pocc",
        })
    manifest = out / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = {"composition": args.composition, "metals": metals, "n_configurations": len(rows), "degeneracy_sum": sum(r["degeneracy"] for r in rows), "atom_counts": sorted({r["atom_count"] for r in rows}), "status": "ok", "protocol": "new_standardized_aflow_pocc"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
