# HESS-Discovery

Scientific code accompanying **Basin-guided joint selection of higher-order carbides: host formation and matrix-cation incorporation**, by Ishan Fernando, Erik Poloni, Michael Reece, Sajad Haq, Charles Footer and Yang Hao.

The framework prioritizes nominally equimolar transition-metal carbides while distinguishing rocksalt host formation from matrix-cation incorporation. The reference universe contains 3,301 unique HEC5?HEC11 compositions drawn from Cr, Hf, Mo, Nb, Re, Sc, Ta, Ti, V, W, Y and Zr.

## Screening framework

Filter 1 uses eight chemical and physical descriptors: mean reference-carbide formation energy, formation gap, electronegativity mismatch, carbon-affinity proxy, minimum reference-carbide melting point, mean valence electron count, carbide formation deviation and metal?metal interaction. Soft Gaussian-mixture responsibilities and literature phase labels supply component support. Smoothed descriptor-wise support terms are averaged into B. These statistical basins are not thermodynamic minima.

The graph-local GNN predicts entropy-forming ability (EFA). The deployed checkpoint retains the archived forward path; registered layers should not be confused with the layers executed by that path. HEC5 holdout and HEC6 data influenced checkpoint selection. Inference reproduction and independent retraining are separate tasks.

Within each cation order, Filter 1 retains a fraction alpha by B; Filter 2 ranks those survivors by EFA and retains fraction eta. The joint frequency f averages inclusion over the endpoint-inclusive 40 ? 40 grid, alpha and eta from 0.05 to 0.50. The reported index is I = (f ? 0.075625)/(1 ? 0.075625). Scores are rounded to eight decimals before descending midranking; cut boundaries are inclusive. The index is a relative priority within the specified candidate universe, not a probability of synthesis or retained cation fraction.

## Layout

- `Supplementary_Data_1/`: screening, descriptor calculation, deployed inference, original training protocols, retention and figure-source routines.
- `Supplementary_Data_2/`: MACE-MP/CHGNet structure generation, energy calculations and stored-energy verification.
- `Supplementary_Data_3/`: experimental figure routines and raw-XRD plotting.
- `validation/NPJ_COMPUTATIONAL_VALIDATION/`: phase benchmarks, independent GNN diagnostics, full-pool dropout and exact candidate-pool tests.
- `validation/NPJ_BUDGET_DEPENDENT_VALIDATION/`: tied-shortlist budgets, aggregation and MCDM comparisons.
- `validation/NPJ_PAIRED_LOCO_VALIDATION/`: paired experimental observation-omission sensitivity using unchanged full-pool priorities and the original 5,000 dropout draws.
- `validation/NPJ_PROCESSING_SENSITIVITY/`: source-specific processing metadata and fixed-chemistry contrasts. These remain separate from the primary retention cohort.
- `scripts/`: release verification, numerical tables, figure sources, timing and validation entry points.
- `configs/` and `docs/`: deployed conventions, provenance and the manuscript reproduction map.

Known source and reported-value issues are listed in `docs/known_issues.md`. The strict manuscript consistency check currently flags one Table S33 VIKOR cell; this release candidate must not be described as having complete numerical manuscript agreement.

## Installation and data

Use Python 3.10 and a separate virtual environment:

```sh
python -m venv .venv
# Activate .venv, then:
python -m pip install -r requirements.txt
```

The research data are supplied separately as `Supplementary_Data_1.zip`, `Supplementary_Data_2.zip` and `Supplementary_Data_3.zip`. They are not committed here. Install the three original archives with:

```sh
python verify_archive.py --install /path/to/archive-directory
python verify_archive.py
```

The installer finds each internal SHA256SUMS manifest and verifies its files; no obsolete archive checksum is hardcoded. The directory containing each manifest becomes the corresponding repository directory. Expected paths include `Supplementary_Data_1/release_artifacts`, `Supplementary_Data_2/foundation_efa_validation` and `Supplementary_Data_3/raw_xrd`.

The additional validation inputs retain the three subdirectories under `validation/` in the companion reproduction-data package prepared with this release. Extract that package at the repository root and verify its JSON checksum manifest with `python scripts/verify_validation_data.py`. No public data URL or DOI is asserted until a deposit is available. See `docs/reproducibility.md` for availability and computational scope.

## Quick start and numerical reproduction

```sh
python scripts/verify_release.py
python scripts/verify_release.py --inference
python scripts/reproduce_tables.py
python scripts/reproduce_figures.py
python scripts/run_full_validation.py
```

The inference option evaluates the selected checkpoint on all 3,301 candidates and compares EFA, support, ranks and joint indices with the frozen tables. It reports floating-point differences explicitly. It does not train a model. The existing data verification reproduces retention/evenness associations from the measured records; the table workflow checks exact pool counts and shortlist results.

For candidate enumeration, descriptor reconstruction and individual stage verification:

```sh
python Supplementary_Data_1/screening/calculate_descriptors.py
python Supplementary_Data_1/analyses/descriptor_support/rebuild_filter1_support.py
python Supplementary_Data_1/screening/verify_joint_selection.py
python scripts/benchmark_screening.py --repeats 5
```

Seven descriptors reproduce from the archived reference inputs. MSI reconstruction differs for 71 deposited candidates; deposited MSI values remain authoritative for the reported screen. This unresolved reference-lookup discrepancy is retained, not silently repaired.

## Figures and extended validation

`docs/manuscript_reproduction_map.csv` covers every main/SI figure and table in the accompanying source. Numeric source panels can be regenerated with `python scripts/reproduce_figures.py --all-components`. Author-supplied artwork inputs are retained separately in `figure_assets/` in the companion package and can be restored with `python scripts/restore_figure_artwork.py`. This restores source assets; it does not reapply manuscript LaTeX overlays or recalculate measurements. Final article layouts include manual assembly; source-panel reproduction must not be described as byte-identical regeneration of the assembled manuscript figures. Experimental scans, summary EDS and supplied microscopy images have distinct provenance; missing raw spectra or run logs are not reconstructed as measurements.

`python scripts/run_full_validation.py` runs stored-output and independent mathematical checks. `--recompute` reruns existing numerical protocols from packaged inputs; it can be substantially slower. Full 5,000-sweep dropout regeneration is available through `validation/NPJ_COMPUTATIONAL_VALIDATION/06_uncertainty_propagation/draw_full_pool.py`, one of five registered seeds per invocation. Saved draws support verification without new inference. MCDM method inventories and exact boundary-tie conventions remain in their source modules.

## Paired observation-omission sensitivity

The separate paired LOCO analysis evaluates nine complete-vector observations and six-composition Y-free and new-specimen subsets. Only experimental evaluation membership changes; computational candidate pools and priorities remain fixed. See [the protocol, results and reproduction instructions](docs/paired_loco_sensitivity.md). Install its separately distributed full reproducibility ZIP with `python scripts/run_paired_loco.py --install /path/to/NPJ_PAIRED_LOCO_FULL_REPRODUCIBILITY.zip --check-only`, then run `python scripts/run_paired_loco.py`. The analysis does not establish uniform superiority across cohorts or shortlist objectives.

## Training and structure calculations

The archived starting-model and selected-model fine-tuning commands are `python Supplementary_Data_1/train_starting_gnn.py` and `python Supplementary_Data_1/finetune_gnn.py`. Use `--check-only` with the latter to check its inputs without training. Running training can produce different parameters and does not replace the frozen release checkpoint.

From `Supplementary_Data_2/`, run `python verify_surrogate_data.py` to verify deposited energies, or `python unpack_configurations.py` to extract structures. New calculations use its separate `requirements-calculation.txt` and model-resource identifiers. AFLOW and licensed VASP resources must be obtained independently where required. No third-party model weights or licensed pseudopotentials are relicensed by this repository.

CPU inference and numerical checks need no GPU. Large dropout arrays and structural ensembles require additional disk/RAM; timing depends on hardware. Timing metadata records warmups, repetitions, one-thread settings and measured stage boundaries.

## Provenance and licensing

Primary retention includes complete-vector minima and separately labelled Cr-specific summaries. Effective cation number is calculated only from complete vectors. Near-background alternatives change ordinal treatment, not measured concentrations. Shared chemistry, source and experimental dependencies are retained; computational perturbations are not new synthesis replicates.

See `CITATION.cff` for the software citation. No publication status or article DOI is implied. `LICENSE` covers author-written code under MIT; experimental data, images, trained weights and third-party materials retain their respective terms. Acquisition and provenance limitations are documented in `docs/reproducibility.md`.
