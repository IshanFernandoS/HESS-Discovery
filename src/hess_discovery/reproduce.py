"""Run distinct scientific reproductions against the unchanged archived inputs."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
from .resources import data_root

SOURCE = Path(__file__).resolve().parents[2]

def copy_input(source, target):
    source, target = Path(source), Path(target)
    if not target.exists() or (source.stat().st_size, source.stat().st_mtime_ns) != (target.stat().st_size, target.stat().st_mtime_ns):
        shutil.copy2(source, target)
    return str(target)

def prepare(root=None):
    """Overlay canonical scientific code on a separate resource working copy.

    Archive-internal paths are preserved for compatibility; installed inputs are
    never overwritten. Identical old code paths share one maintained source file.
    """
    root = data_root(root)
    from .data import verify_supplementary
    verify_supplementary(root)
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    settings = json.loads((SOURCE / "configs/reproduction.json").read_text())
    for name in ["Supplementary_Data_1", "Supplementary_Data_2", "Supplementary_Data_3", "validation"]:
        source = root / name
        if source.is_dir():
            shutil.copytree(source, work / name, dirs_exist_ok=True, copy_function=copy_input)
    for old, new in {**settings["scientific_code_aliases"], **settings["resource_aliases"]}.items():
        target = work / old
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + f".stage-{os.getpid()}")
        shutil.copy2(SOURCE / new, temporary)
        os.replace(temporary, target)
    from .archive_inputs import prepare_inputs
    prepare_inputs(work)
    return work, settings

def run(analysis, root=None, all_components=False):
    work, settings = prepare(root)
    if analysis not in settings["analyses"]:
        raise ValueError("Unknown analysis: " + analysis)
    if analysis == "efa_benchmarks":
        from .benchmarks import stage_resources
        stage_resources(work, root)
    env = dict(os.environ, HESS_DATA_ROOT=str(data_root(root)), HEC_DATA1_SCREENING=str(work / "Supplementary_Data_1/screening"), NPJ_DATA1_SCREENING=str(work / "Supplementary_Data_1/screening"), HEC_DATA1_ROOT=str(work / "Supplementary_Data_1"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    (work / "docs").mkdir(exist_ok=True)
    if analysis in {"selection_budgets", "multicriteria", "uncertainty", "reported_values"}:
        endpoint = work / "validation/NPJ_BUDGET_DEPENDENT_VALIDATION/02_experimental_endpoints/build_endpoints.py"
        subprocess.run([sys.executable, str(endpoint)], cwd=work, env=env, check=True)
        from .archive_inputs import measured_budget_summaries
        measured_budget_summaries(work)
    if analysis == "selection_budgets":
        base = work / "validation/NPJ_BUDGET_DEPENDENT_VALIDATION"
        for name in ["run_budget_analysis.py", "analyse_decisions.py"]:
            subprocess.run([sys.executable, str(base / name)], cwd=work, env=env, check=True)
    if analysis == "uncertainty":
        base = work / "validation/NPJ_BUDGET_DEPENDENT_VALIDATION/08_uncertainty_and_robustness"
        for name in ["uncertainty_budgets.py", "robustness_comparisons.py"]:
            subprocess.run([sys.executable, str(base / name)], cwd=work, env=env, check=True)
    if analysis == "multicriteria":
        from .preference_inputs import prepare_masks
        prepare_masks(work)
        base = work / "validation/NPJ_BUDGET_DEPENDENT_VALIDATION/16_MCDM_benchmarks"
        if not (base / "07_preference_robustness/run_manifest.json").exists():
            subprocess.run([sys.executable, str(base / "07_preference_robustness/run_smaa.py")], cwd=work, env=env, check=True)
        uncertainty = base / "06_uncertainty_propagation"
        if not (uncertainty / "score_generation.json").exists():
            subprocess.run([sys.executable, str(uncertainty / "run_mcdm_uncertainty.py")], cwd=work, env=env, check=True)
        if not (uncertainty / "analysis_seconds.txt").exists():
            subprocess.run([sys.executable, str(uncertainty / "analyse_mcdm_uncertainty.py")], cwd=work, env=env, check=True)
        if not (uncertainty / "direct_HV_budget_performance.csv").exists():
            subprocess.run([sys.executable, str(uncertainty / "direct_hv_uncertainty.py")], cwd=work, env=env, check=True)
    if analysis in {"candidate_pools", "reported_values"}:
        base = work / "validation/NPJ_COMPUTATIONAL_VALIDATION/02_candidate_pool_sensitivity"
        if not (base / "exact_size_matched_rho_distribution.csv").exists():
            subprocess.run([sys.executable, str(base / "run_pool_analysis.py")], cwd=work, env=env, check=True)
        if analysis == "candidate_pools" and not (base / "all_order_extension_runtime.json").exists():
            # Summarize the original pilot before the fixed-seed all-order extension.
            helper = "import pandas as pd; from extend_all_order_stability import HERE,summary; summary(pd.read_csv(HERE/'all_order_pool_stability.csv')).to_csv(HERE/'all_order_pool_stability_summary.csv',index=False)"
            subprocess.run([sys.executable, "-c", helper], cwd=base, env=env, check=True)
            subprocess.run([sys.executable, str(base / "extend_all_order_stability.py")], cwd=work, env=env, check=True)
    # The observation driver expects empty result directories, not replacement inputs.
    if analysis == "observation":
        for folder in ["00_audit", "02_baseline_reproduction", "03_primary_nine_compositions", "04_y_free_sensitivity", "05_new_experimental_series", "06_paired_comparisons", "07_rank_stability", "08_correlation_sensitivity", "09_source_sensitivity", "10_figures", "11_tables", "12_overleaf", "14_reports", "15_tests"]:
            (work / "validation/NPJ_PAIRED_LOCO_VALIDATION" / folder).mkdir(parents=True, exist_ok=True)
        from .archive_inputs import independent_observation_references
        independent_observation_references(work)
    for command in settings["analyses"][analysis]:
        arguments = ["--all-components"] if analysis == "figures" and all_components else []
        subprocess.run([sys.executable, str(work / command), *arguments], cwd=work, env=env, check=True)
    return work

def main():
    settings = json.loads((SOURCE / "configs/reproduction.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis", choices=list(settings["analyses"]))
    p.add_argument("--data-root", type=Path)
    p.add_argument("--all-components", action="store_true", help="Include all originally supported numerical figure components")
    a = p.parse_args()
    if a.all_components and a.analysis != "figures":
        p.error("--all-components applies to figures only")
    print("Outputs:", run(a.analysis, a.data_root, a.all_components))

if __name__ == "__main__":
    main()
