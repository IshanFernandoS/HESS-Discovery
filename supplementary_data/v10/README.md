# V10 supplementary data

The [manuscript directory](../../manuscript/v10/) contains the editable LaTeX source, tables, figure assets and bibliography. The two submission PDFs are in [compiled_pdfs](../../manuscript/v10/compiled_pdfs/). To build the combined document, run the following from `manuscript/v10/`.

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Data 1 and 2

Extract both Data 1 ZIPs into the **same parent directory**. Each is a complete ZIP with different members under `Supplementary_Data_1/`. Extract Data 2 alongside it. The three ZIPs here are byte-identical to the full submission files. The compact edition overlaps these files.

Each extracted directory contains `SHA256SUMS.txt`. On a system with GNU coreutils, run `sha256sum -c SHA256SUMS.txt` inside each directory before running the scripts. Use a working copy for reproduction because some commands write verification reports.

| Working directory | Files and commands |
| --- | --- |
| `Supplementary_Data_1/` | `README.txt` and `DATA_GUIDE.txt` define cohorts and endpoints. `manuscript_tables/` contains the active manuscript tables and bibliography. Run `python verify_data.py` and `python figure_generation/verify_joint_selection_baselines.py` for the frozen scores and numerical summaries. |
| `Supplementary_Data_1/` | Run `python verify_models.py` for frozen inference, `python incremental_value_audit_20261016/scripts/verify_ranks_and_budgets.py` for the selection budgets, and `python reproduce_source_figures.py` for source-data plots. See the supplied requirements files for each environment. |
| `Supplementary_Data_2/` | Run `python verify_surrogate_data.py` for configuration hashes, stored energies and rank summaries. `foundation_efa_validation/REPRODUCTION.txt` identifies the publication plot command and `publication_rank_metrics.csv` identifies the selected GNN benchmark. |

## Data 3 and experimental figures

The [public Data 3 directory](Supplementary_Data_3/) contains the six measured XRD scans, EDS summaries, sample mapping, figure scripts, display inputs, fonts and label-edit manifests. Its [original README](Supplementary_Data_3/README.md) describes the **full submission archive** and gives the commands. The final figure PDFs are in [manuscript/v10/figures](../../manuscript/v10/figures/).

The five collaborator PDFs in the full archive's `sources/` directory are available to holders of the submission package. Redistribution permission was not supplied. The experimental-figure script requires `sources/Erik_HEC10_Characterization_2026.pdf` to reproduce the Sc+Y piston trace in Fig. S18. Supply that file from an authorized copy before running the script. The Fig. 1A label command uses the included original figure and font and runs from the public files alone.

## Source archive SHA-256

| Supplied archive | SHA-256 |
| --- | --- |
| HEC_SA_Refined_v10.zip | `745b97ee48b81b4317caf125d0cde1a18c69369084b0cb21322a76a8e7f7b53b` |
| Supplementary_Data_1_Full_v10_Part_A.zip | `8af8a671696dd3859060e1403d6f42c375f0b11f516449e31c744b843c8f89a4` |
| Supplementary_Data_1_Full_v10_Part_B.zip | `3059de74af5404b0927641c6ee53743cadb0f7420edc0c050f1cd4f9fc308559` |
| Supplementary_Data_2_Full_v10.zip | `47420f1aad69c62d5d0783697580f7064c5b5f04d725f7f7c23b9f323ad1b8b9` |
| Supplementary_Data_3_Full_v10.zip | `86b4796c2f1ce4bc51c793bb98f87ba419f507950712fdbfef480d3db87e1822` |
