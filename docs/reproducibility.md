# Scientific reproduction

Install the package and required inputs as described in [data and models](data_and_models.md). Run finite-grid and composition checks with:

```sh
python -m unittest discover -s tests -v
python -m hess_discovery.verify --inference --output regression.csv
```

Archive-backed tests use the same data configuration as the API. Missing data and optional model dependencies are reported as blocked/skipped rather than as passing scientific comparisons. `verify` compares original and recalculated quantities at the existing tolerances. It distinguishes preservation of the known 71 MSI differences from successful raw MSI reconstruction.

Distinct research analyses are available through one entry point:

```sh
python -m hess_discovery.reproduce reference
python -m hess_discovery.reproduce pretrained
python -m hess_discovery.reproduce descriptors
python -m hess_discovery.reproduce phase
python -m hess_discovery.reproduce efa_benchmarks
python -m hess_discovery.reproduce candidate_pools
python -m hess_discovery.reproduce selection_budgets
python -m hess_discovery.reproduce multicriteria
python -m hess_discovery.reproduce uncertainty
python -m hess_discovery.reproduce processing
python -m hess_discovery.reproduce atomistic
python -m hess_discovery.reproduce observation
python -m hess_discovery.reproduce reported_values
```

Pass `--data-root` when using a nondefault resource location. Outputs are written to that resource directory's `work/` tree. `configs/reproduction.json` retains the compatibility paths needed by the existing data packages while the public implementations use scientific names. It identifies one maintained source for identical old snapshots. Independently different architectures or scientific protocols remain distinct. No original data package is rewritten to accommodate the source layout.

| Scientific result | Reproduction |
| --- | --- |
| 3,301 candidates; original order and joint indices; 993/498 cuts; 201/498 matched overlap; retention/evenness associations | `verify` and `reproduce reference` |
| Eight-input fitted support and graph-local EFA; HEC5 guard/HEC6 predictions | `verify --inference` and `reproduce pretrained` |
| Raw reference reconstruction and MSI diagnosis | `reproduce descriptors` |
| Phase calibration/label/seed diagnostics | `reproduce phase` |
| Transfer and search-efficiency benchmarks | `reproduce efa_benchmarks` |
| Exhaustive and all-order competitor-pool sensitivity | `reproduce candidate_pools` |
| Exact boundary ties, selection-budget outcomes and baselines | `reproduce selection_budgets` |
| Multi-criteria/preference comparisons and paired draw summaries | `reproduce multicriteria` |
| Original full-pool and separate matched-order dropout ensembles | `reproduce uncertainty` |
| Repeated-chemistry processing contrasts | `reproduce processing` |
| MACE-MP/CHGNet stored energies, structures and settings | `reproduce atomistic` |
| Paired composition-omission benchmarks | `reproduce observation` |
| Published shortlist/cohort numeric targets | `reproduce reported_values` |

`reproduce figures` regenerates the retention source panels; `reproduce figures --all-components` runs all originally supported numerical figure components. Final artwork may include manual assembly. `reproduce timing` measures current hardware using the original stage definitions. These commands do not invent missing raw spectra, scan records, fitting resources or original wall-clock timings.

`python -m hess_discovery.verify --research` runs the principal stored-output checks, retaining nonzero status for failed published-value comparisons. The current Table S33 reference uses 0.9656 for the VIKOR Y-free evenness cell, and all 66 displayed cells are compared at the original tolerances. See [technical notes](technical_notes.md).

The optional atomistic environment and exact ensemble/energy definitions are documented in [structure-resolved calculations](atomistic_calculations.md).

Training and new atomistic calculations are optional and are not part of lightweight reproduction. The original training seeds, splits, checkpoint-selection logic, graph paths and model hyperparameters are retained. Use `python training/train_gnn.py --help`, `python training/finetune_gnn.py --help` and `python training/fit_basin.py --help` for their original options. New checkpoints and fits must be written separately and must not replace the deployed artifacts.

Extended commands reconstruct necessary intermediates from the release inputs using the original algorithms and fixed seeds. The dependency-listed benchmark model freezes are included in models/benchmark_reference/. First execution of candidate-pool and multi-criteria verification can take several minutes; subsequent checks reuse their working outputs. Missing-data failures remain nonzero and are not successful scientific reproductions.
