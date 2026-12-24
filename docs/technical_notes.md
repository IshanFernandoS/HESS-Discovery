# Technical scope

## Descriptor provenance

Seven descriptors reconstruct from the source workbook within the unchanged 1e-8 tolerance. MSI differs for 71 of 3,301 compositions. The source lookup contains Nbâ€“W = +0.027; an isolated diagnostic using âˆ’0.027 reproduces the deposited MSI values, including three empty-pair cases whose median fallback changes from 0.023 to 0.011. Agreement alone does not establish the physical source value. The two descriptor workbooks contain no formulas or pair-interaction source table resolving the sign. Deposited MSI, fitted geometry, model weights and screening outputs remain unchanged. A check preserving the mismatch count is not independent MSI reconstruction.

## Numerical precision and statistical scope

Checkpoint inference uses the original 5e-4 absolute EFA tolerance. Frozen predictions and actual float32 inference are distinct modes; near-tied EFA percentiles can differ without changing joint indices. No training reproducibility is inferred from inference agreement.

Dropout arrays with different seeds and candidate scopes remain separate. Fractions of draws, overlapping omission analyses and regional EDS uncertainties are descriptive sensitivity quantities, not independent synthesis replications or probabilities of correct ordering.

Table S33 uses 0.9656 for VIKOR Y-free evenness; the reconstructed value is 0.9655560375340901. All 66 cells are checked at the original displayed-precision tolerances.

## Extended verification inputs

The extended implementations use the three supplementary archives plus the dependency-listed frozen benchmark resources supplied with this repository. Existing checks retain their original numerical tolerances. Structure manifests, cohort interfaces, preference masks and shortlist intermediates are reconstructed deterministically; no model is retrained or dropout ensemble resampled. The additional frozen models are benchmark references, distinct from the deployed checkpoint in Data 1.

## Experimental and DFT records

The canonical Data 3 matrix file is `data/matrix_compositions.csv` (Table S21). Historical source locators inside immutable Data 1 records retain their original labels. No filename alias is required.

Deposited EDS means and SDs do not supply missing spectra, region counts, detection limits or synthesis logs. Exact historical HEC6 execution settings and the Ti potential variant have not been established from original calculation outputs. Hardware-independent representative templates do not resolve that provenance gap. No scientific input or reported value is adjusted to remove these limitations.
