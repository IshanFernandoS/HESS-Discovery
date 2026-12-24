# Scientific methodology

## Domain and descriptors

The reference universe contains all 3,301 equimolar five- through eleven-metal combinations of Cr, Hf, Mo, Nb, Re, Sc, Ta, Ti, V, W, Y and Zr, in the original metal and cation-order sequence. `(HfNbTaTiZr)C5` and `(Hf,Nb,Ta,Ti,Zr)C` denote the same equimolar monocarbide.

The eight inputs are mean reference-carbide formation energy, formation gap, electronegativity mismatch, carbon-affinity proxy, minimum reference-carbide melting point, mean valence-electron count, carbide-formation deviation and metal-metal interaction index (MSI). References are CrC, HfC, MoC, NbC, Re2C, ScC, TaC, TiC, VC, WC, YC2 and ZrC. Formation energies and interaction proxies use eV per atom; melting points use kelvin. The original oriented min-max normalization is retained.

`calculate_descriptors(source="deposited")` supplies the deployed inputs; `source="source_lookup"` reconstructs their references. Seven descriptors agree within 1e-8. MSI differs for 71 compositions: 33 HEC5, 25 HEC6, 11 HEC7 and two HEC8. The lookup uses Nb-W = +0.027; a diagnostic -0.027 reproduces deposited MSI, including three empty-pair median fallbacks changing from 0.023 to 0.011. Neither workbook resolves the physical source sign. Deposited values remain authoritative for this implementation; no unverified sign correction is adopted.

## Basin support and EFA

The fitted scaler and 28-component full-covariance Gaussian mixture remain fixed. Responsibilities and 35 single-phase/ten multiphase labels give component support with symmetric unit pseudocounts. Each descriptor uses its original 20-quantile-bin partition and three-bin centred rolling mean. The eight support terms average to B, rounded to eight decimals. Subsets retain the fitted full-universe geometry. Statistical basins are not thermodynamic free-energy minima.

Graphs contain intended metals and carbon with the original node and directed-edge features. The checkpoint registers two GATv2 layers; its single normalization block executes the first attention layer. Graph normalization is graph-local; dropout, attention pooling and readout are unchanged.

`predict_efa()` and default screening perform checkpoint inference. Frozen-prediction mode is explicit. CPU inference tolerance is 5e-4 inverse eV per atom. HEC5 guard and HEC6 observations influenced checkpoint selection; these are distinguished from held-out evaluation. Training remains separate from inference.

## Ranking and integration

Within each order, descending average ranks of eight-decimal scores become `(rank - 0.5)/N`. Filter 1 applies alpha to B; Filter 2 reranks EFA among survivors and applies eta, with inclusive boundaries. Both fractions use 40 endpoint-inclusive cuts from 0.05 to 0.50; selection over 1,600 pairs gives `I = (f - 0.075625)/(1 - 0.075625)`.

Matched-budget EFA integrates fractional boundary weights with the same expected selection size and normalization. Own-threshold EFA uses raw inclusion frequency across its 40 cuts. Reference screening returns full-universe priorities; custom screening recomputes ranks among supplied competitors while retaining all model parameters. Priorities depend on competitor membership.
