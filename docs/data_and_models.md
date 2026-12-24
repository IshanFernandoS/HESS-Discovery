# Data and pretrained models

The research data are supplied as three separate archives:

| Archive | Contents | Payload files |
| --- | --- | ---: |
| `Supplementary_Data_1.zip` | Descriptors, fitted geometry, weights, screening, endpoints and sensitivity inputs | 104 |
| `Supplementary_Data_2.zip` | MACE-MP/CHGNet configurations, energies and settings | 20 |
| `Supplementary_Data_3.zip` | Matrix EDS, figure inputs, six XRD patterns and SPS curves | 21 |

Each also contains `SHA256SUMS.txt`. No archive-level checksum is hardcoded. Install without extracting or repacking:

```sh
python -m hess_discovery.data --supplementary /path/to/archives
```

Use `--datasets 1` for pretrained screening alone. `--root /path/to/resources` selects the installation directory; analysis commands use `--data-root`, or the shared `HESS_DATA_ROOT` variable. Root-level, single-directory and legacy double-directory manifests have identical verification requirements. Checksums, coverage, duplicate names, path safety and conflicts are checked before installation.

Resources default to `~/.cache/hess-discovery`. The package does not search workstation directories. Extended reproduction stages all three datasets into a separate `work/` tree; installed payloads are never rewritten.

## Derived compatibility inputs

`configs/archive_resource_map.json` maps released inputs to the relative paths used by the maintained scientific implementations. Structure manifests are reconstructed from exact energy-table paths and configuration identifiers. Released complete-vector records and saved 5,000-pass priorities supply tied-shortlist and paired omission inputs. No dropout ensemble is resampled. Independent exact-subset calculations provide a separate check of paired outcome expectations.

`configs/observation_methods.csv` preserves method roles and labels. Two compact processing-reference JSON files contain ten source-specific composition vectors and necessary scope metadata absent from the three archives. Source DOIs and locators are retained; matrix-region and specimen-level measurements remain separate.

The additional frozen GNN benchmark references are supplied in models/benchmark_reference/ and verified against configs/benchmark_resources.json. Preference, candidate-pool and uncertainty intermediates are reconstructed with the original fixed seeds and algorithms. No extra validation archive is required. See [technical scope](technical_notes.md) and [reproduction](reproducibility.md).

## Integrity and rights

`configs/scientific_artifact_hashes.json` records artifact identities. The deployed checkpoint SHA-256 is `1bfa6021665cd666bdfa4ab6449643f1d4e7ef7acfc9992bd7317a520fbc6473`.

MIT covers author-written code. Measurements, microscopy, trained artifacts and third-party resources retain their terms. VASP and PAW-PBE potentials require separate licences. Representative DFT templates do not establish historical execution parameters or potential variants.

Optional new surrogate calculations use the separate [calculation environment](../validation/atomistic/requirements-calculation.txt) and [ensemble conventions](atomistic_calculations.md). They are unnecessary for verifying stored energies.
