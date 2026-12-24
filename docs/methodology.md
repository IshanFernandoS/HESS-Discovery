# Scientific workflow

## Composition domain and descriptor inputs

The reference domain contains every distinct equimolar five- through eleven-metal combination from Cr, Hf, Mo, Nb, Re, Sc, Ta, Ti, V, W, Y and Zr. Candidate order follows the original metal sequence and increasing cation order. The archived formula `(HfNbTaTiZr)C5` represents the equimolar monocarbide convention; `(Hf,Nb,Ta,Ti,Zr)C` is accepted as equivalent input notation.

The eight active inputs are mean reference-carbide formation energy, formation gap, electronegativity mismatch, carbon-affinity proxy, minimum reference-carbide melting point, mean valence-electron count, carbide-formation deviation and the metal?metal interaction index (MSI). Reference assignments are CrC, HfC, MoC, NbC, Re2C, ScC, TaC, TiC, VC, WC, YC2 and ZrC. These assignments and the deposited oriented min?max normalization are retained. Formation energies and interaction proxies are in eV per atom; the melting-point reference is in kelvin. The source lookup and feature definitions are implemented in `reference_carbides.py` and `descriptors.py`.

`calculate_descriptors(source="deposited")` returns the original descriptor inputs for supported identities. These are model inputs, not expected EFA, support or index outputs. The full reference universe already covers the supported equimolar domain. `source="source_lookup"` separately reconstructs the raw references. Seven descriptors reconstruct within 1e-8; the MSI source discrepancy is described in [technical notes](technical_notes.md). No alternative MSI values are substituted into the deployed model.

## Basin support

The deployed geometry uses the original fitted scaler and 28-component full-covariance Gaussian mixture. No scaler or mixture is refitted during prediction or custom-pool screening. Soft responsibilities and the original 35 single-phase and ten multiphase labels determine component support with symmetric unit pseudocounts. Component-weighted support is mapped through each descriptor's original 20-quantile-bin partition and three-bin centred rolling mean. The arithmetic mean of the eight descriptor terms, rounded to eight decimals, is B.

The bin geometry and calibration remain those of the original full reference universe when evaluating a subset. The API recomputes this mapping from the mixture and calibration records; it does not read an expected B column as its prediction. Statistical basins are not calculated thermodynamic free-energy minima.

## Graph-local EFA prediction

Each graph contains the intended metal nodes and one carbon node, with the original element-feature table and directed edge attributes. The deployed state registers two GATv2 layers, but its forward loop follows the single registered normalization block and executes the first attention layer. Graph normalization receives the graph-local batch labels. The original dropout, activation, attention pooling and linear readout are unchanged. Registered modules and the actually executed forward path are distinguished explicitly.

`predict_efa()` performs actual inference with the selected checkpoint. `screen(predictions="inference")` uses that calculation. `predictions="frozen"` explicitly uses deposited EFA inputs when reproducing the exact reported ranking. CPU inference is checked at the original absolute tolerance of 5e-4 in inverse eV per atom; it is not advertised as bitwise training reproduction. The selected checkpoint and feature inputs are verified by their original hashes.

The starting training and fine-tuning procedures remain in `training/`. HEC5 holdout-guard and HEC6 observations influenced checkpoint selection. Training is separate from pretrained use and is never launched by the default API or verification commands.

## Conditional ranking and integrated selection

For each cation order independently, scores are rounded to eight decimals and descending average ranks are converted to `(rank - 0.5)/N`. Filter 1 keeps candidates at or below alpha by the B midpoint quantile. Filter 2 reranks EFA within those survivors and applies eta. Boundaries are inclusive. Selection is integrated over the same 1,600 alpha/eta pairs, with both retained fractions on the endpoint-inclusive 40-point grid from 0.05 to 0.50. The original reference fraction is 0.075625:

`I = (f - 0.075625)/(1 - 0.075625)`.

The EFA-only matched-budget control integrates fractional boundary weights so that its expected size equals the conditional screen at every grid pair. Its integrated index retains the same normalization. The own-threshold EFA control is the raw inclusion frequency over its 40 cuts. No expected indices are required as inputs to the computational API; assertions against deposited indices are separate regression checks.

## Reference and custom pools

`screen(pool="reference")` ranks against all original competitors, then returns the requested identities. `pool="custom"` changes competitor membership and therefore recomputes ranks and joint indices within the supplied pool. Both modes use the same pretrained GNN, frozen descriptor inputs, fitted calibration, threshold grid and normalization. Custom-pool priorities should not be interpreted as unchanged reference-universe scores or as evidence for unsupported elements or stoichiometries.
