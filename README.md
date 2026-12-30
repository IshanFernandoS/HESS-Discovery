# HESS-Discovery

Computational screening of higher-order high-entropy carbides using eight-input descriptor-based phase support, graph-local neural-network prediction of entropy-forming ability (EFA), conditional EFA ranking and joint selection.

Accompanying manuscript: *Computational screening and experimental characterization of higher-order high-entropy carbides*.

## Installation

Use Python 3.10 or later in an activated virtual environment:

```sh
python -m pip install -e ".[models,validation]"
```

## Data

Obtain the accompanying `Supplementary_Data_1.zip`, `Supplementary_Data_2.zip` and `Supplementary_Data_3.zip`, place them together, and install:

```sh
python -m hess_discovery.data --supplementary /path/to/archives
```

The installer checks all 136 files in these three archives; no additional comparison archive is needed. Use a fresh data directory when changing releases. Set `HESS_DATA_ROOT` to choose a resource directory; the default is `~/.cache/hess-discovery`. Data 1 alone supports screening (`--datasets 1`). Extended EFA benchmarks fetch their separate frozen resources from GitHub only when requested.

## Screening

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

This performs checkpoint inference and ranks against the reference universe. Use `pool="custom"` for supplied competitors, or `predictions="frozen"` for deposited predictions. The supported domain contains 3,301 equimolar HEC5-HEC11 compositions from 12 metals.

## Joint-selection index

For selection frequency $f$ over the established 40-by-40 threshold grid:

$$
I = \frac{f-0.075625}{1-0.075625}.
$$

## Verification

```sh
python -m unittest discover -s tests -v
python -m hess_discovery.verify
python -m hess_discovery.verify --inference
python -m hess_discovery.reproduce reference
```

See [methodology](docs/methodology.md), [reproduction](docs/reproducibility.md), [atomistic calculations](docs/atomistic_calculations.md), and the [screening example](examples/screen_candidates.py).

## Citation and licence

Citation metadata are in [CITATION.cff](CITATION.cff). The [MIT licence](LICENSE) covers author-written code; data, trained artifacts and third-party resources retain their applicable terms.
