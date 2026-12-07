# Basin-guided joint selection of higher-order carbides: host formation and matrix-cation incorporation

HESS-Discovery contains the code for screening 3,301 equimolar HEC5–HEC11 compositions drawn from Cr, Hf, Mo, Nb, Re, Sc, Ta, Ti, V, W, Y and Zr. The experimental comparison concerns cation incorporation in the carbide matrix of six characterized HEC9/HEC10 samples with a shared eight-metal base. The HEC11 synthesis attempt was processing-censored.

## Screening method

Filter 1 uses eight descriptors: mean reference-carbide formation enthalpy, formation gap, electronegativity mismatch, carbon affinity, minimum reference-carbide melting point, mean valence-electron count, carbide-formation dispersion and the metal–metal interaction index (MSI). A 28-component, full-covariance Gaussian mixture assigns soft memberships. Phase support uses 35 single-phase and 10 multiphase labels with symmetric unit pseudocounts. Each descriptor maps support through up to 20 quantile bins with three-bin smoothing. The basin score averages the eight terms.

The GNN predicts entropy-forming ability (EFA) from composition graphs. Of 35 features per element, 34 enter one active GATv2 convolution and the last defines the edge attribute. The convolution averages 32 heads across four output channels. Graph-local GraphNorm, activation dropout and attention pooling precede scalar readout. The 490 HEC5 training compositions are distinct from the 55 HEC5 and 22 HEC6 compositions used for checkpoint selection.

Within each cation order, Filter 1 ranks candidates by basin support and Filter 2 ranks survivors by predicted EFA. Scores are rounded to eight decimal places before midranking. For selection frequency `f` across a 40 × 40 grid spanning 0.05–0.50 in each retained fraction, the joint-selection index is `I = (f − 0.075625) / (1 − 0.075625)`. At retained fractions 0.30 and 0.50, 993 candidates pass Filter 1 and 498 pass both filters. The retention comparisons use fixed screening scores. Baseline comparisons and score-to-outcome calibration were developed after characterization.

## Data and installation

Obtain the three supplementary archives accompanying the research and place them together in a directory outside the checkout. Each code directory mirrors the data directory of the same name.

| Archive | Contents |
| --- | --- |
| `Supplementary_Data_1.zip` | Candidate scores, descriptor inputs, fitted models, retention records and sensitivity analyses |
| `Supplementary_Data_2.zip` | MACE-MP and CHGNet configuration energies, structures, settings and reference comparisons |
| `Supplementary_Data_3.zip` | Experimental characterization summaries, matrix EDS compositions, figure inputs and six raw XRD scans |

Use Python 3.10. From the repository root, create and activate a virtual environment (`source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in PowerShell).

```sh
python -m venv .venv
# Activate the environment, then run:
python -m pip install -r Supplementary_Data_1/requirements.txt -r Supplementary_Data_2/requirements.txt -r Supplementary_Data_3/requirements.txt
python verify_archive.py --install "/path/to/archive-directory"
python verify_archive.py
```

The installer locates each internal `SHA256SUMS.txt`, verifies every listed file and installs the contents beside the code. Data 1 and 3 have two nested directories with the same name. Data 2 has one. If extracting manually, copy the **contents of the directory containing the manifest** into the matching repository directory. For example, the resulting paths include `Supplementary_Data_1/release_artifacts`, `Supplementary_Data_2/foundation_efa_validation` and `Supplementary_Data_3/raw_xrd`. Run `python verify_archive.py` again to check the extracted files.

## Supplementary Data 1: screening and retention

Run these commands from `Supplementary_Data_1/`. The default workflow uses the fitted models and the frozen candidate universe.

| Command | Result |
| --- | --- |
| `python verify_data.py` | Candidate universe, reference counts, retention and evenness correlations, and figure statistics |
| `python verify_models.py` | CPU inference with the selected checkpoint and Filter-1 support for all 3,301 candidates |
| `python screening/verify_joint_selection.py` | Joint index, EFA-only threshold frequencies and matched-budget controls |
| `python screening/calculate_descriptors.py` | Candidate enumeration, raw descriptor reconstruction and MSI differences |
| `python analyses/descriptor_support/rebuild_filter1_support.py` | Descriptor normalization and individual phase-support terms |
| `python analyses/descriptor_support/verify_pseudocounts.py` | Pseudocount sensitivity of basin scores, ranks and retained sets |
| `python reproduce_source_figures.py` | Source plots for Figs. 1–4 and S13 in `reproduced_figures/` |
| `python analyses/filter_ablation/plot_filter_ablation.py` | Fig. S16 |
| `python analyses/pooled_pool_sensitivity/reproduce_pooled_sensitivity.py` | Pooled candidate-pool sensitivity, Table 3 |
| `python analyses/candidate_pool_deletion/scripts/rank_sensitivity.py` | Specimen omission and near-background Y rank sensitivity |
| `python analyses/candidate_pool_deletion/scripts/pool_sensitivity.py` | Candidate-pool perturbations |
| `python analyses/candidate_pool_deletion/scripts/composition_rank_sensitivity.py` | Rank preservation under 10–80% deletion |
| `python analyses/candidate_pool_deletion/scripts/plot_figures.py` | Candidate-pool sensitivity figures |
| `python analyses/selection_budget/scripts/verify_ranks_and_budgets.py` | Retention under pooled and within-order selection budgets |
| `python analyses/selection_budget/scripts/plot_selection_budgets.py` | Selection-budget figure |
| `python analyses/gnn_dropout/recompute_matched_pairs.py` | Fig. 4A from 5,000 deposited dropout passes per matched pair |
| `python analyses/verify_table_s27.py` | Group-held-out calibration errors for retention and evenness |

Fig. 4B uses the Table S12 matrix ratios. Fig. 4C reads `data/figure4/Figure4C_composition_paths.csv` and highlights the highest index among the displayed compositions at each order. Fig. S13 uses the sample-omission and candidate-pool draws. Main-figure source plots can be assembled into the article layout separately.

**Descriptor provenance.** Seven raw descriptors reproduce from the reference-carbide workbook to its reported precision. For MSI, the original tuple-key lookup and pair-energy list reproduce 3,230 of 3,301 deposited values. The reconstruction writes the 71 differences to `screening/reproduced/msi_differences.csv`. The reported rankings use the deposited MSI values in `release_artifacts/basin_inputs.csv`.

**Optional model fitting.** To run the original BIC search, use `python screening/fit_basin.py reproduced_fit` with a new output directory. For the HEC5 starting-model training routine, use `python train_starting_gnn.py`. For the selected graph-local fine-tuning protocol, use `python finetune_gnn.py`; it starts from the deposited original checkpoint and selects on HEC6 MAE subject to the HEC5 holdout guard. Use `python finetune_gnn.py --check-only` to check inputs and baseline predictions without training.

## Supplementary Data 2: structure-resolved calculations

Run from `Supplementary_Data_2/`.

| Command | Result |
| --- | --- |
| `python verify_surrogate_data.py` | EFA and rank comparisons from stored configuration energies and structure manifests |
| `python foundation_efa_validation/representative_ensembles/scripts/plot_external_rank_validation.py` | Fig. S15 and its source data |
| `python unpack_configurations.py` | Extract the 39,502 structure files for independent calculations |

For new energy calculations, use a separate checkout and install `requirements-calculation.txt` from Data 2. Model identifiers are in the archive's `foundation_efa_validation/model_resources.json`. AFLOW topology generation requires an AFLOW executable. See the [calculation protocol](Supplementary_Data_2/foundation_efa_validation/REPRODUCTION.txt).

## Supplementary Data 3: experimental figures

Run from `Supplementary_Data_3/`.

| Command | Result |
| --- | --- |
| `python plot_xrd.py` | Six XRD scans in raw counts and normalized to the matrix (111) reflection |
| `python publication_figures/update_publication_figures.py` | Fig. 2, the first page of Fig. S18, and Figs. S19 and S27 |

For **both pages of Fig. S18**, supply the accompanying supplementary materials PDF containing the complete HEC10 Sc+Y SPS panel:

```sh
python publication_figures/update_publication_figures.py --supplementary-pdf "/path/to/supplementary-materials.pdf"
```

The script reads the compressed image directly from the PDF and checks its decoded pixels against the reference. The Data 3 montage contains an abbreviated trace for this specimen. Outputs are written to `publication_figures/reproduced/outputs/`.

## Citation and licence

See [CITATION.cff](CITATION.cff) for the software citation. The [MIT licence](LICENSE) covers author-written software. Experimental data, images, model weights and third-party software retain their respective terms.
