# Data and pretrained models

Resources are stored outside the source tree, by default in `~/.cache/hess-discovery`. Set `HESS_DATA_ROOT` or use an explicit `data_root` argument to choose another location. The package does not search a developer's workstation for hidden inputs.

| Use | Required resources |
| --- | --- |
| Enumeration and finite-grid unit tests | Package only |
| Pretrained EFA inference, B, reference/custom screening | Supplementary Data 1 |
| Foundation-potential energy verification | Supplementary Data 2 and the documented reference inputs |
| Experimental characterization plots | Supplementary Data 3, with supporting screening inputs where required |
| Extended phase, transfer, budget and uncertainty benchmarks | Original supplementary data plus `HESS_validation_data_npj_20261222.zip` |
| Paired observation-omission analysis | Original data plus `NPJ_PAIRED_LOCO_FULL_REPRODUCIBILITY.zip` |

The existing additional archive names are retained as input identifiers; the public source folders use scientific analysis names. No publication status, repository DOI or public deposit URL is implied by those names. Release assets remain subject to the authors' distribution approval.

## Install unchanged archives

```sh
python -m hess_discovery.data --supplementary /path/to/archives --datasets 1
```

Use `--datasets 1 2 3` for all three original ZIPs. Each supplementary archive's own SHA256SUMS manifest is verified; no obsolete archive-level checksum is hardcoded. The original single- and double-directory archive roots are supported. Differing existing files are preserved and reported as conflicts.

```sh
python -m hess_discovery.data --validation /path/to/HESS_validation_data_npj_20261222.zip
python -m hess_discovery.data --observation /path/to/NPJ_PAIRED_LOCO_FULL_REPRODUCIBILITY.zip
```

Use `--root /path/to/resources` with any command to select another location. An already installed data directory can be imported using `--from-directory`; only known checksum-listed scientific inputs are copied. Original archives, datasets, checkpoints and manifests are not edited. The optional observation installer reads only its required frozen inputs and independently archived numerical references, not its full report/output tree.

## Resource integrity and rights

The deployed checkpoint SHA-256 is `1bfa6021665cd666bdfa4ab6449643f1d4e7ef7acfc9992bd7317a520fbc6473`. `configs/scientific_artifact_hashes.json` records the original scientific artifact identities. Data 1 includes the fitted geometry/scaler, element features, descriptor references, model-development inputs and frozen reference priorities. Data 2 supplies structure-resolved ensembles, energy outputs and settings; Data 3 supplies experimental characterization inputs.

Raw model/data inputs remain separate from `work/`, where reproduction commands stage their working files and outputs. The maintained code is materialized into the archive-internal layout there so existing relative imports and scientific assertions remain usable without publishing duplicate source snapshots. Installed resources are not overwritten by analysis.

MIT applies to author-written software, not automatically to measurements, microscopy, trained weights or external models. AFLOW, VASP resources and licensed pseudopotentials must be obtained under their own terms where a calculation requires them. No new public release assets or external repository deposits are created by installation.

Optional new MACE-MP/CHGNet calculations retain their original [calculation dependencies](../validation/atomistic/requirements-calculation.txt) and [structure/energy conventions](atomistic_calculations.md). Use a separate calculation environment; do not substitute or overwrite the deposited energies.
