# HESS-Discovery

HESS-Discovery screens and prioritizes equimolar higher-order high-entropy carbides using physics-informed descriptors, graph neural network predictions of entropy-forming ability (EFA), and threshold-integrated joint selection.

## Installation and quick start

Use Python 3.10 or later in a virtual environment:

```sh
python -m pip install -e ".[models,validation]"
python -m hess_discovery.data --supplementary /path/to/archives
```

The data command installs the three original supplementary archives into a separate cache and verifies their internal checksums. Set `HESS_DATA_ROOT` or pass `data_root=` to use another location.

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

This performs actual checkpoint inference and ranks against the original full reference universe. Use `pool="custom"` to rank only the supplied competitors, or `predictions="frozen"` for explicitly declared reproduction of the deposited EFA predictions. Neither option refits a model.

## Computational workflow

Eight descriptor inputs define the fitted Gaussian-mixture basin-support mapping. A graph-local GNN predicts EFA. Within each cation order, candidates first pass a basin-support cut and then an EFA cut conditional on those survivors. Inclusion is integrated across the original 40 ? 40 grid of retained fractions from 0.05 to 0.50:

$$I = \frac{f-0.075625}{1-0.075625}.$$

Scores are rounded to eight decimals before descending midpoint ranking, with average ranks for ties and inclusive cut boundaries. The index depends on competitor membership; it is a screening priority, not an experimental retention estimate. [Methodology](docs/methodology.md) describes the model, descriptors, calibration and numerical conventions.

## Supported compositions

The supported domain contains all 3,301 equimolar HEC5?HEC11 compositions drawn from Cr, Hf, Mo, Nb, Re, Sc, Ta, Ti, V, W, Y and Zr. Unsupported elements, cation orders and explicitly nonconforming carbon stoichiometries raise errors. The deposited descriptor inputs are retained, including MSI values whose reconstruction from the available lookup remains unresolved; [technical notes](docs/technical_notes.md) describe the evidence.

## Data, examples and verification

- [Data and pretrained models](docs/data_and_models.md): required files, archive installation, permissions and resource locations.
- [Executable examples](examples/screen_candidates.py): individual EFA predictions, reference screening and custom-pool ranking using real compositions.
- [Scientific reproduction](docs/reproducibility.md): reference results, model benchmarks, uncertainty, selection budgets, processing comparisons and observation sensitivity.

```sh
python -m unittest discover -s tests -v
python -m hess_discovery.verify --inference
```

Model weights and large data remain outside Git. The validation implementations retain distinct scientific analyses while identical source snapshots share one maintained implementation. Training commands are provided separately and are not needed to use the pretrained models.

## Citation and licence

See [CITATION.cff](CITATION.cff) for the software citation. Author-written code is distributed under the [MIT licence](LICENSE). Data, microscopy, pretrained artifacts and third-party resources retain their applicable terms; the software licence does not relicense those materials.
