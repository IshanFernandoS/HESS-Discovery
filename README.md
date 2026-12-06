# HESS-Discovery

Code for *Basin-guided joint selection of higher-order carbides: host formation and
matrix-cation incorporation* by I. Fernando, E. Poloni, Y.-o. Cha, M. Reece, S. Haq,
C. Footer and Y. Hao.

The data are published with the paper as Supplementary Data 1–3. This repository
holds the code that reads them. Each folder here matches one Supplementary Data
archive, so the scripts find their inputs once the archives are extracted in place.

| Folder | Code | Data in the matching Supplementary Data archive |
| --- | --- | --- |
| `Supplementary_Data_1/` | Joint-selection index, checks of the reported statistics, sensitivity analyses, GNN and Filter-1 inference | Scores for the 3,301 candidates, GNN weights, Filter-1 model, retention records, analysis results |
| `Supplementary_Data_2/` | Structure generation, MACE-MP/CHGNet energies, EFA and rank comparisons | Structures, energies, model identifiers |
| `Supplementary_Data_3/` | XRD plots and figure assembly | Raw XRD scans, EDS summaries, characterization reports, image panels |

## Setup

1. Clone this repository.
2. Download Supplementary Data 1–3 and extract each archive into the repository
   root. The files land in `Supplementary_Data_1/`, `Supplementary_Data_2/` and
   `Supplementary_Data_3/` next to the code. Extracted data are ignored by git.
3. Install the packages for the folder you want to run (Python 3.10 or later):

   ```sh
   pip install -r Supplementary_Data_1/requirements.txt
   ```

Each folder has its own `requirements.txt`. Run the commands below from inside
that folder. Scripts compare their results with the stored values and write
only to `outputs/`, `reproduced/` or `reproduced_figures/` folders.

## Supplementary Data 1: screening, retention and sensitivity analyses

| Command | Result |
| --- | --- |
| `python verify_data.py` | File checksums and the main reported statistics |
| `python screening/verify_joint_selection.py` | Joint-selection index and EFA-only controls for all 3,301 candidates |
| `python reproduce_source_figures.py` | Source-data plots for Figs. 1–4 |
| `python verify_models.py` | GNN EFA predictions and Filter-1 scores from the released model files (needs PyTorch) |
| `python analyses/descriptor_support/rebuild_filter1_support.py` | Filter-1 support for all candidates |
| `python analyses/filter_ablation/plot_filter_ablation.py` | Fig. S16 |
| `python analyses/pooled_pool_sensitivity/reproduce_pooled_sensitivity.py` | Table 3 |
| `python analyses/candidate_pool_deletion/scripts/rank_sensitivity.py` | Table 2 |
| `python analyses/candidate_pool_deletion/scripts/pool_sensitivity.py` | Fig. 4B |
| `python analyses/candidate_pool_deletion/scripts/composition_rank_sensitivity.py` | Section S25 |
| `python analyses/candidate_pool_deletion/scripts/plot_figures.py` | Section S25 figures |
| `python analyses/selection_budget/scripts/verify_ranks_and_budgets.py` | Section S26 |
| `python analyses/selection_budget/scripts/plot_selection_budgets.py` | Section S26 figure |
| `python analyses/gnn_dropout/recompute_matched_pairs.py` | Fig. 4A, Sections S20 and S27 |

`methods_code/` contains the GNN training and Filter-1 fitting code. It imports
modules from the project workspace that are not part of this repository, so it
does not run on its own; `verify_models.py` reproduces the reported predictions
and scores from the released weights and fitted mixture model.

## Supplementary Data 2: MACE-MP and CHGNet calculations

| Command | Result |
| --- | --- |
| `python verify_surrogate_data.py` | Every EFA value and rank correlation recomputed from the stored energies; structure manifests checked against the archive |
| `python foundation_efa_validation/representative_ensembles/scripts/plot_external_rank_validation.py` | Fig. S15 |
| `python unpack_configurations.py` | Extracts the 39,502 structure files |

`foundation_efa_validation/REPRODUCTION.txt` describes the settings.
`foundation_efa_validation/calculation_scripts/` generated the structures and
energies; these scripts need `ase`, `mace-torch`, `chgnet` and the model releases
listed in `model_resources.json`.

## Supplementary Data 3: experimental records and diffraction patterns

| Command | Result |
| --- | --- |
| `python plot_xrd.py` | The six XRD scans (Table S51), normalized and as raw counts |
| `python publication_figures/update_publication_figures.py` | Figs. 2, S18, S19 and S27 from the scans, image panels and characterization reports |
