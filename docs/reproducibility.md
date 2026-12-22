# Reproduction scope

The authoritative manuscript export identifies five main figures, two main tables, sixteen supplementary figures and thirty-three supplementary tables. Their complete map is manuscript_reproduction_map.csv. The source manuscript is intentionally not included in the code release.

The reference checkpoint SHA-256 is 1bfa6021665cd666bdfa4ab6449643f1d4e7ef7acfc9992bd7317a520fbc6473. Current CPU inference agrees with stored EFA to the existing absolute tolerance 5e-4. Four within-order EFA percentile positions differ under current floating-point inference; no frozen joint indices change. Stored EFA remains the source for exact reported ranking reproduction. This is not a claim of bitwise model-training reproducibility.

The three original supplementary manifests cover 106, 35 and 13 files. Validation source code and numeric inputs preserve existing relative paths for compatibility. Reference snapshots within validation are intentional provenance/dependency resources, not alternative selected models.

Additional validation data are in a separate local release candidate; no permanent public deposit has yet been assigned. Until that deposit is approved, an external reader needs that companion package in addition to the original three archives. Verification and output-regeneration commands fail explicitly if their inputs are absent.

Full-pool dropout arrays are large and remain outside Git. The five archived sampling seeds are 11, 23, 42, 71 and 101. Reproduction reads those paired arrays; it does not replace them with independent candidate draws. Independent retraining diagnostics are separate from deployed-checkpoint dropout. Full inference regeneration can be run from the original seed/count script after inspecting its arguments.

Mean and SD experimental summaries are deposited; unprovided EDS region spectra/counts and instrument detection limits cannot be reconstructed from them. Existing microscope/profile source assets support the corresponding assembled source plots. Later source audits identified unresolved run-level processing provenance. Current manuscript statements and numeric raw metadata are preserved separately; repository preparation has not resolved conflicting nominal/actual temperatures or inferred missing dwell/pressure values.

The article includes manually assembled panels and illustration elements. Available numerical panels can be regenerated; exact final artwork assembly is not automated for every figure. The reproduction map distinguishes this from missing source measurements. The lattice-reflection fitting and recovered SPS-chart transformation underlying the revised artwork require separate exact source linkage where not identified in the deposited scripts.

Model weights, measured compositions, descriptor values and screening scores are unchanged. The 71 MSI lookup reconstruction differences remain unresolved; no alternative values have been substituted. Foundation-potential agreement is a cross-model diagnostic, not an independent experimental validation of EFA or retention.

Timing verification reruns the measured workflow on current hardware. Exact historical wall-clock seconds are not acceptance criteria. Configuration loading is excluded from the documented stage benchmark. No new GNN training or foundation-model simulations are needed for lightweight reproduction.

On Windows, clone into a short directory and enable `git config core.longpaths true` in that checkout. Archived reference trees preserve long names to keep existing scripts compatible.

Two dropout ensembles are deposited. The matched-pair analysis uses the complete HEC9/HEC10 order pools (220 + 66 candidates), with seeds 42, 123, 2024, 2025 and 2026. The extended HEC5?HEC11/shortlist analysis uses all 3,301 candidates and seeds 11, 23, 42, 71 and 101. They are distinct stochastic samples. Their counts need not coincide. `python scripts/verify_dropout_ensembles.py` independently verifies all 20,000 archived matched-query indices from the first ensemble; shortlist checks use the second. Neither ensemble is overwritten to match the other.

The current strict full-validation entry point finishes with the Table S33 consistency check and returns nonzero for the documented VIKOR cell. This is not waived by the independent computational checks. See known_issues.md before claiming publication readiness.
