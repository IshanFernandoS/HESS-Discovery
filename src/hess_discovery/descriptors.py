"""Reference descriptors and independently checked source reconstruction."""
from itertools import combinations
import numpy as np
import pandas as pd
from .reference_carbides import REFERENCES, binary_carbide_formation_energy
from .composition import canonical_composition
from .resources import supplementary

def reference_descriptors(compositions, data_root=None):
    """Read frozen descriptor inputs, not predicted EFA, support or selection outputs.

    The original reference universe exhausts the supported equimolar domain.
    Its deposited MSI input is retained because 71 source-lookup reconstructions
    remain inconsistent. This input reuse is explicit; no descriptor model is refit.
    """
    path = supplementary(1, data_root) / "analyses/descriptor_support/inputs/descriptor_inputs.csv"
    frame = pd.read_csv(path, float_precision="round_trip").set_index("Composition")
    names = [canonical_composition(c) for c in compositions]
    missing = set(names) - set(frame.index)
    if missing:
        raise ValueError("No faithful frozen descriptor input exists for: " + ", ".join(sorted(missing)))
    return frame.loc[names].reset_index()

def reconstruct_descriptors(compositions, data_root=None):
    """Calculate the eight source-lookup descriptors; do not replace deposited MSI."""
    table = pd.read_excel(supplementary(1, data_root) / "release_artifacts/descriptor_sources/Descriptors-2.xlsx", sheet_name="Sheet1")
    props = table.set_index("Binary Carbide").loc[list(REFERENCES)]
    props.index = props.index.str.extract(r"^([A-Z][a-z]?)", expand=False)
    pairs = {p: e for p, e in binary_carbide_formation_energy.items() if e is not None}
    rows = []
    import re
    for name in compositions:
        formula = canonical_composition(name)
        metals = re.findall(r"[A-Z][a-z]?", formula.split(")")[0])
        subset = props.loc[metals]
        h = subset["Formation Energy/ eV per atom"].to_numpy(float)
        chi = subset["Electronegativity"].to_numpy(float)
        energies = [pairs[p] for p in combinations(metals, 2) if p in pairs]
        rows.append({"Composition": formula, "Average Formation Enthalpy": h.mean(),
                     "Formation Gap": h.mean() - h.min(), "Electronegativity Mismatch": chi.std(),
                     "Carbon Affinity": h.max(), "Minimum Carbide Melting Point": subset["Carbide Melting Point"].min(),
                     "Average Valence Count": subset["Valence e Count"].mean(), "Carbide Formation Deviation Index": h.std(),
                     "Metastable Segregation Index": min(energies) if energies else np.median(list(pairs.values()))})
    return pd.DataFrame(rows)
