# Reproduction

## Inputs and installation

Install with `python -m pip install -e ".[models,validation]"` and obtain the three accompanying research archives:

| Archive | Contents | Payload files |
| --- | --- | ---: |
| `Supplementary_Data_1.zip` | Descriptors, geometry, deployed weights, screening and sensitivity inputs | 100 |
| `Supplementary_Data_2.zip` | Structures, surrogate energies and settings | 16 |
| `Supplementary_Data_3.zip` | Matrix EDS, SEM, XRD, SPS and figure inputs | 20 |

```sh
python -m hess_discovery.data --supplementary /path/to/archives
python -m unittest discover -s tests -v
python -m hess_discovery.verify
python -m hess_discovery.verify --inference --output regression.csv
```

The installer checks the three archives against the release inventory and records verified file hashes locally. macOS ZIP metadata is ignored; all scientific payload files remain checksum-verified. No additional comparison archive or external checksum file is required. It also accepts earlier archives with embedded manifests. Files can be at the ZIP root or inside one or two matching dataset folders. `--datasets 1` installs screening inputs alone. Installer `--root`, analysis `--data-root`, or `HESS_DATA_ROOT` selects the resource directory. Running `python -m hess_discovery.data` verifies installed manifests. Deployed artifact identities are in `configs/scientific_artifact_hashes.json`.

## Analyses

```sh
python -m hess_discovery.reproduce reference
python -m hess_discovery.reproduce pretrained
python -m hess_discovery.reproduce descriptors
python -m hess_discovery.reproduce phase
python -m hess_discovery.reproduce efa_benchmarks
python -m hess_discovery.reproduce candidate_pools
python -m hess_discovery.reproduce selection_budgets
python -m hess_discovery.reproduce uncertainty
python -m hess_discovery.reproduce processing
python -m hess_discovery.reproduce atomistic
python -m hess_discovery.reproduce reported_values
python -m hess_discovery.reproduce figures
```

These cover reference identities/indices; pretrained support/EFA; descriptor references; phase calibration; transfer/search comparisons; competitor pools; exact tied budgets/baselines; stored dropout; processing contrasts; surrogate structures/energies; numerical targets; and figure sources, respectively. All three archives are required for these extended entry points.

`reproduce phase_recompute` reconstructs both reported source-held-out prediction vectors using the frozen geometry and deposited fold memberships.

Outputs are separate under the resource directory's `work/`; installed inputs remain unchanged. `configs/reproduction.json` maps compatibility paths to maintained implementations. Intermediates derive from released records and stored draws using original algorithms and seeds. Independent verification implementations remain separate. Candidate-pool calculations can take several minutes.

## Optional benchmark resources

Only `reproduce efa_benchmarks` downloads the frozen transfer/search references from the [existing GitHub release](https://github.com/IshanFernandoS/HESS-Discovery/releases/tag/v1.0.0). To prefetch for offline execution:

```sh
python -m hess_discovery.benchmarks
```

The 49,106,168-byte asset is SHA-256 verified using `configs/benchmark_download.json`. Its 234 unique files restore 254 original identities listed in `configs/benchmark_resources.json`; all model bytes, seed histories and freeze checksums are preserved. The verified content-addressed cache is reused offline. Ordinary screening and other reproduction modes require no benchmark download. No additional journal data archive is required.

## Scope

Missing inputs/dependencies and failed comparisons retain nonzero or explicitly skipped status. Lightweight CI tests software fixtures; archive-backed checks establish numerical reproduction. MSI source scope is documented in [methodology](methodology.md).

EDS means/SDs do not establish missing spectra, region counts, detection limits or synthesis logs. The canonical Data 3 matrix file is `data/matrix_compositions.csv`. Two processing JSON resources retain ten source-specific vectors, DOI/locator metadata and separate matrix/specimen scopes. Dropout fractions and regional uncertainties are descriptive sensitivities, not independent synthesis replication.

`reproduce figures` generates numerical/source panels, including released SEM, EDS, SPS and XRD. Final artwork includes manual assembly. After preceding analyses, `reproduce figures --all-components` generates additional supported components. `verify --research` runs the principal checks together. Optional `reproduce timing` measures current hardware; original timings are reaggregated from deposited records. Optional training commands in `training/` expose `--help`; new outputs must remain separate. For the optional substitution-pair cross-check, set `HESS_SUBSTITUTION_PAIR_REFERENCE` to its reference CSV. Atomistic settings and historical DFT scope are [documented separately](atomistic_calculations.md).
