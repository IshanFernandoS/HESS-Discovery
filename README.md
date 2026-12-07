# HESS-Discovery

Software accompanying *Basin-guided joint selection of higher-order carbides: host formation and matrix-cation incorporation* by Ishan Fernando, Erik Poloni, Young-ok Cha, Michael Reece, Sajad Haq, Charles Footer and Yang Hao.

This code ranks equimolar carbide compositions and compares their scores with experimental matrix-region cation incorporation. The screen covers all 3,301 combinations of five to eleven metals drawn from Cr, Hf, Mo, Nb, Re, Sc, Ta, Ti, V, W, Y and Zr.

## Method

**Filter 1.** Eight descriptors encode mean carbide formation enthalpy, formation gap, electronegativity mismatch, carbon affinity, minimum carbide melting point, mean valence-electron count, carbide-formation dispersion and metal–metal interactions. A 28-component, full-covariance Gaussian mixture provides soft memberships. Component phase support uses 35 single-phase and 10 multiphase labels with symmetric unit pseudocounts. Each descriptor maps support through up to 20 quantile bins with three-bin smoothing. The basin score is the mean of the eight support terms.

**Filter 2.** From 35 features per element, 34 are passed to a single active GATv2 message-passing block and the last defines the edge attribute. Its 32 averaged attention heads produce four channels, followed by graph-local GraphNorm, activation dropout, attention pooling and scalar EFA prediction. Attention and activation dropout are both 0.2 during training. The HEC5 split contains 490 training and 55 model-selection compositions. Checkpoint selection also used 22 HEC6 references. The released graph-local checkpoint corresponds to epoch 170 at learning rate 0.0002.

**Joint selection.** Within each cation order, candidates are ranked by basin support and then by predicted EFA within the retained set. Ties use average ranks after rounding to eight decimals. A candidate's selection frequency `f` on a 40 × 40 grid of retained fractions (0.05–0.50 for each filter) gives `I = (f − 0.075625) / (1 − 0.075625)`. At α = 0.30 and η = 0.50, Filter 1 retains 993 candidates and both stages retain 498. Of these, 201 also appear on the size-matched EFA shortlist.

**Experimental scope.** Six characterized HEC9/HEC10 samples share an eight-metal base. The attempted HEC11 composition was processing-censored. Retention refers to local matrix composition. The combined comparison comprises 12 reports on 11 chemistries, including source-specific Cr measurements. Rank comparisons and score-to-outcome calibration were developed after characterization using fixed screening scores. These three datasets cover the primary matched series and specified literature cohorts.

## Data and installation

Download the three ZIP files from the [v1.0.0 release](https://github.com/IshanFernandoS/HESS-Discovery/releases/tag/v1.0.0). The folder inside each ZIP matches its code directory. Place the ZIPs in the root of a checkout of the same tag. The internal manifests cover **154 files** in total (106 in Data 1, 35 in Data 2 and 13 in Data 3), excluding the three manifests themselves.

| Archive | Contents | SHA-256 |
| --- | --- | --- |
| `Supplementary_Data_1.zip` | Frozen scores, fitted models, inputs, retention records and sensitivity analyses | `93de5ac5db1fea8ff39775182e7b68b5f2ba9da35f91d79c3d34018e8d9e9754` |
| `Supplementary_Data_2.zip` | Structure ensembles, stored MACE-MP/CHGNet energies, reference EFA and rank comparisons | `f5dec3f403aaa68e12a55206dbe7d048ef0e5595617325c51d371cb9f3e40a69` |
| `Supplementary_Data_3.zip` | Experimental characterization summaries, matrix EDS compositions, publication figure inputs and six raw XRD scans | `f139acf50b79ebb27af29c02b3af3f64b54cd1b9918cb110b70d37dbdd97705c` |

From the repository root, use a Python 3.10 virtual environment. Activate it with `source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in PowerShell after creating it. All three verification workflows can share this environment.

```sh
python -m venv .venv
# Activate .venv, then run:
python -m pip install -r Supplementary_Data_1/requirements.txt -r Supplementary_Data_2/requirements.txt -r Supplementary_Data_3/requirements.txt
python verify_archive.py --zip
python -m zipfile -e Supplementary_Data_1.zip .
python -m zipfile -e Supplementary_Data_2.zip .
python -m zipfile -e Supplementary_Data_3.zip .
python verify_archive.py
```

Run each command below from the folder named in its heading. Use a new working copy for optional structure or energy generation. The standard workflow uses the deposited weights and energies.

## Supplementary Data 1: screening and retention

| Command | Output or check |
| --- | --- |
| `python verify_data.py` | Data 1 checksums, candidate counts, Fig. 3 and Fig. 4 statistics, Table S12 Sc ratio |
| `python verify_models.py` | GNN predictions and eight-input Filter-1 support for all candidates |
| `python screening/verify_joint_selection.py` | Joint indices, EFA-only controls, threshold budgets and retention correlations |
| `python analyses/descriptor_support/rebuild_filter1_support.py` | Per-descriptor support terms from the stored responsibilities |
| `python reproduce_source_figures.py` | Source-data plots for Figs. 1–4 and S13; manuscript layout was assembled separately |
| `python analyses/filter_ablation/plot_filter_ablation.py` | Fig. S16 |
| `python analyses/pooled_pool_sensitivity/reproduce_pooled_sensitivity.py` | Pooled candidate-pool sensitivity, Table 3 |
| `python analyses/candidate_pool_deletion/scripts/rank_sensitivity.py` | Six-specimen rank, omission and near-background Y sensitivity |
| `python analyses/candidate_pool_deletion/scripts/pool_sensitivity.py` | Fig. S13 candidate-pool perturbations |
| `python analyses/candidate_pool_deletion/scripts/composition_rank_sensitivity.py` | Table 2 and Table S42, composition ranks at 10–80% deletion |
| `python analyses/candidate_pool_deletion/scripts/plot_figures.py` | Section S25 figures |
| `python analyses/selection_budget/scripts/verify_ranks_and_budgets.py` | Section S26 ranks and selection budgets |
| `python analyses/selection_budget/scripts/plot_selection_budgets.py` | Section S26 figure |
| `python analyses/gnn_dropout/recompute_matched_pairs.py` | Fig. 4A matched-pair differences from 5,000 deposited dropout passes per pair |
| `python analyses/verify_table_s27.py` | Table S27 group-held-out calibration errors for retention and evenness |

### Figure 4 and Fig. S13 source data

Run `python reproduce_source_figures.py` from `Supplementary_Data_1/`. Each panel is written to `reproduced_figures/` as PDF, SVG and PNG.

| Panel | Deposited input under Data 1 | Output stem |
| --- | --- | --- |
| Fig. 4A, matched-pair dropout | `data/figure4/query_indices_by_pass.csv` and `paired_delta_summary.csv` in the same folder | `figure4A_all_dropout_passes` |
| Fig. 4B, Sc incorporation | `data/experimental/TableS12_matrix_composition.csv` (cation ratios and between-region SDs) | `figure4B_matrix_ratios` |
| Fig. 4C, composition-expansion paths | `data/figure4/Figure4C_composition_paths.csv` (indices, evidence symbols, parent nodes and highlighted path) | `figure4C_composition_paths` |
| Fig. S13, sample omission and candidate-pool perturbations | `data/figure4/panelB_summary_derived.csv` (plotted counts), `data/figure4/panelB_draw_level_derived.csv` (200 draws per row) | `figureS13_candidate_pool_fractions` |

The Fig. 4A source plot includes all 5,000 passes per pair. The manuscript crops the displayed histograms at ΔI = −0.27. In Fig. 4C the dark path connects the highest index **among the displayed compositions** at each successive order. The two Fig. S13 input files retain their original `panelB_` prefix in the deposit.

## Supplementary Data 2: surrogate energies and structures

| Command | Output or check |
| --- | --- |
| `python verify_surrogate_data.py` | Per-composition EFA and rank correlations from stored energies, HEC6 comparisons and structure manifests |
| `python foundation_efa_validation/representative_ensembles/scripts/plot_external_rank_validation.py` | Fig. S15 and supporting source data |
| `python unpack_configurations.py` | Extract all 39,502 deposited structure files |

The verification reads stored energies. For new energy calculations, use a separate working copy and install `requirements-calculation.txt`. The structures, model releases and calculation settings are documented in `foundation_efa_validation/REPRODUCTION.txt` and `foundation_efa_validation/model_resources.json`. AFLOW topology generation also requires an AFLOW executable.

## Supplementary Data 3: experimental figures

| Command | Output or check |
| --- | --- |
| `python plot_xrd.py` | Six measured XRD scans, as raw counts and normalized to the matrix (111) reflection |
| `python publication_figures/update_publication_figures.py` | Figs. 2, S18, S19 and S27 from six XRD scans, deposited micrographs and the Sc+Y SPS display |

Figure 2 uses the six raw XRD scans and the deposited SEM and matrix-composition figure inputs from Data 3. For Fig. S18, the repository supplies `publication_figures/scy_sps_display.png`, the plot-area image from the submitted HEC10 Sc+Y SPS panel. It reproduces the displayed trace. The other SPS panels come from the Data 3 montage.

From `Supplementary_Data_3/`, run `python publication_figures/update_publication_figures.py`. The script writes `figure2_current.pdf` and the two pages of Fig. S18, `figS_full_experimental_grid_part1.pdf` and `figS_full_experimental_grid_part2.pdf`, to `publication_figures/reproduced/outputs/`.

## Citation and licence

Ishan Fernando, *HESS-Discovery*, version 1.0.0. See [CITATION.cff](CITATION.cff) for the software citation and the manuscript above for the scientific study.

The [MIT licence](LICENSE) covers the author-written software. The experimental data and images, model weights and third-party software remain subject to their respective terms.
