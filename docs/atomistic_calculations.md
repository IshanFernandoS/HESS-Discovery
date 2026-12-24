# Atomistic calculations

Run `python -m hess_discovery.reproduce atomistic` to verify stored energies and 39,502 structures. Within the resulting `work/Supplementary_Data_2/` directory:

```sh
python verify_surrogate_data.py
python foundation_efa_validation/representative_ensembles/scripts/plot_external_rank_validation.py
python unpack_configurations.py
```

Verification recomputes EFA and rank comparisons from configuration energies. Plots compare 22 HEC6 compositions with POCC-DFT references and the GNN with surrogate models across HEC7-HEC11. Source code resides in `validation/atomistic/`.

Representative structures are ordered B1 rocksalt supercells with equimolar metal cations, carbon anions and seed 42. HEC7-HEC11 uses 200 configurations per composition at a = 4.5 angstrom. HEC6 uses nested 50/100/200/400 ensembles at 4.5 angstrom and 200 configurations at 4.4/4.6 angstrom.

The AFLOW-POCC surrogate comparison transfers symbols onto 541 standardized six-cation topologies, using header degeneracies. This regenerated comparison ensemble is distinct from the original POCC-DFT configurations.

Stored static, unrelaxed CPU calculations use MACE-MP medium (2023-12-03; mace-torch 0.3.16; float32) and CHGNet 0.3.0 bundled with chgnet 0.4.2. Representative EFA is inverse unweighted sample SD of energy per atom (ddof = 1); POCC EFA uses degeneracy weighting.

Data 2 contains 10,000 higher-order representative energy rows, 17,600 HEC6 representative rows and 11,902 POCC rows per model. Energy tables carry exact structure identities; derived manifests preserve these paths. The POCC comparison uses its deposited GNN reference; deployed-checkpoint verification is separate.

Optional new calculations require [calculation dependencies](../validation/atomistic/requirements-calculation.txt), deposited `model_resources.json` and the original generation/energy scripts. VASP and PAW-PBE require separate licences. Original HEC6 execution records and the Ti potential variant remain incomplete; representative templates cannot establish historical MPI counts, memory, compiler or exact execution settings. Stored-energy verification does not resolve that provenance.
