# Known reproducibility issues

1. **Reported-value mismatch in Table S33.** The VIKOR six-Y-free-composition mean evenness is printed as 0.9670. The deposited equal-weight, EFA-dropout results give 0.9655560375340901 (0.9656 to four decimals). Both the 5000-draw expected-value array and the aggregated CSV give this value. The other 65 displayed values in that table match their archived outputs at manuscript precision. `python scripts/verify_table_S33.py` intentionally fails on this cell. No manuscript value, result array, weight or scoring rule was altered to remove the failure. This must be reconciled by the authors before claiming complete agreement with the current manuscript.

2. **MSI reference lookup.** Seven raw descriptors reconstruct; 71 of 3301 MSI values differ from the reconstruction using the archived pair lookup. The deployed descriptor table is preserved. Frozen support/selection verification succeeds, but complete raw-input provenance is not certified for MSI.

3. **Experimental source scope.** Deposited EDS means and SDs do not provide missing region counts, raw spectra or detection limits. Some run-specific processing provenance and the exact revised SPS transformation/lattice-fit artwork scripts remain unavailable. Final source artwork is archived separately, with manual assembly distinguished from computational regeneration.

4. **Inference versus training.** Deployed CPU EFA agrees within 5e-4, with four changed within-order EFA percentile positions and zero changed joint indices in the checked environment. This is numerical inference reproduction, not bitwise training reproducibility. Independent training/foundation-energy simulations were not rerun in release preparation.

5. **Two dropout ensembles.** Original matched-order seed/scope files and later complete-universe files are distinct, internally verifiable ensembles. See dropout_ensemble_provenance.json. Different sampled counts across them do not justify substituting one ensemble into a figure generated from the other.
