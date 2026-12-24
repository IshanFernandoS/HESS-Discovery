# HESS-Discovery

Scientific software accompanying *Computational screening and experimental characterization of higher-order high-entropy carbides*.

HESS-Discovery prioritizes equimolar carbides using eight descriptor inputs, a Gaussian-mixture basin-support model and a graph-local neural network for entropy-forming ability (EFA). Screening applies EFA ranking conditional on the descriptor-supported set within each cation order.

## Installation

Use Python 3.10 or later in an activated virtual environment:

```sh
python -m pip install -e ".[models,validation]"
```

The `models` extra enables pretrained inference; `validation` adds numerical and plotting dependencies. Training and new atomistic calculations use separate workflows.

## Supplementary data

Obtain `Supplementary_Data_1.zip`, `Supplementary_Data_2.zip` and `Supplementary_Data_3.zip` accompanying the research. Place them together and run:

```sh
python -m hess_discovery.data --supplementary /path/to/archives
```

The installer verifies each internal SHA-256 manifest and installs 104, 20 and 21 payload files respectively. Root-level manifests and single- and double-directory layouts are supported. Existing conflicting files are preserved. Set `HESS_DATA_ROOT` to choose a resource directory instead of `~/.cache/hess-discovery`.

## Screening example

```python
from hess_discovery import HESSDiscovery

model = HESSDiscovery.from_pretrained()
candidates = model.generate_candidates(
    elements=["Hf", "Mo", "Nb", "Ta", "Ti", "V", "W", "Zr", "Sc", "Y"],
    orders=[8, 9, 10],
)
results = model.screen(candidates)
results.to_csv("screening_results.csv", index=False)
```

This runs the deployed checkpoint and ranks against the full reference universe. Use `pool="custom"` to rank among the supplied competitors or `predictions="frozen"` to verify deposited predictions. The supported domain comprises 3,301 equimolar HEC5–HEC11 compositions from 12 metals.

## Joint-selection index

The selected fraction, $f$, is integrated over the established 40 × 40 threshold grid:

$$
I = \frac{f-0.075625}{1-0.075625}.
$$

Scores are rounded to eight decimals before descending midpoint ranking; ties receive average ranks and cut boundaries are inclusive. The index is a candidate-pool-dependent screening priority. See [methodology](docs/methodology.md) for descriptors, calibration and numerical conventions.

## Verification

```sh
python -m unittest discover -s tests -v
python -m hess_discovery.verify
python -m hess_discovery.verify --inference
python -m hess_discovery.reproduce reference
python -m hess_discovery.reproduce atomistic
```

These distinguish deposited-input verification from checkpoint inference. Lightweight CI uses synthetic software fixtures and does not establish archive-backed scientific reproduction. Independent reconstruction currently reproduces seven descriptors; MSI raw-source provenance remains unresolved.

- [Data and models](docs/data_and_models.md): installation and resource locations.
- [Scientific reproduction](docs/reproducibility.md): commands, input scope and conventions.
- [Technical scope](docs/technical_notes.md): source limitations and extended verification requirements.
- [Examples](examples/screen_candidates.py): pretrained and custom-pool screening.

## Citation and licence

See [CITATION.cff](CITATION.cff). Author-written code uses the [MIT licence](LICENSE). Experimental data, trained artifacts and third-party resources retain their applicable terms. No article DOI or publication status is implied.
