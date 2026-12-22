# Data definitions

Canonical Composition identifies unordered nominal metal sets plus the cation count; n_metals is the number of intended metal species. The candidate table has 3,301 distinct identifiers.

Basin_score is the eight-input support mean; Predicted_EFA is the stored graph-local model prediction, in inverse eV/atom units. joint_index is the normalized frequency over 1,600 ordered cutoff pairs. Raw EFA, within-order EFA percentile, conditional within-Filter-1 EFA rank and EFA-only frequency are different quantities and remain separately labelled.

r_min is the minimum matrix-to-nominal intended-cation ratio for complete-vector records. Cr-specific source summaries are explicitly distinct endpoints. N_eff_over_n is exp(-sum p log p)/n using a complete closed metal-cation vector. Zero contributions use the mathematical limit; near-background values are not newly assigned a detection threshold.

record_id identifies an extracted report or measurement scope, not necessarily an independent synthesis. Composition, specimen, source and conservative dependence groups are distinct. Repeated Guo processing conditions and Qin specimen conditions retain one chemistry-specific score. Qin whole-area measurements are excluded from the strict matrix cohort. Local APT, binder regions and source-defined Cr measurements retain their scope labels.

Processing contrasts distinguish Guo matrix measurements from Qin specimen-level EDS. Annealing temperature/time, preliminary heat treatment and additional graphite are recorded separately. Numeric source values and scope-specific contrasts are retained; unknown conditions are not untreated controls.

Exact shortlist routines integrate all feasible tied boundary subsets. Pseudocount sensitivity changes model support only within that labelled diagnostic. Dropout files store paired inference scenarios, not additional experimental observations. The immutable deployed values are not replaced by model-development sensitivities.
