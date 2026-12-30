"""Enumerate candidates, reconstruct descriptors and compare with the archived inputs."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ("CrC", "HfC", "MoC", "NbC", "Re2C", "ScC", "TaC", "TiC", "VC", "WC", "YC2", "ZrC")
# Mixed-metal carbide formation-energy proxies in eV per atom (Materials Project).
binary_carbide_formation_energy = {
    ('Sc','Ti'):None, ('Sc','V'):0.179, ('Sc','Cr'):None, ('Sc','Y'):0.096,
    ('Sc','Zr'):-0.015, ('Sc','Nb'):0.1, ('Sc','Mo'):None, ('Sc','Hf'):-0.002,
    ('Sc','Ta'):None, ('Sc','W'):None, ('Sc','Re'):-0.261, ('Ti','V'):0.093,
    ('Ti','Cr'):0.084, ('Ti','Y'):0.364, ('Ti','Zr'):0.038, ('Ti','Nb'):0.054,
    ('Ti','Mo'):-0.134, ('Ti','Hf'):0.029, ('Ti','Ta'):0.084, ('Ti','W'):0.023,
    ('Ti','Re'):-0.352, ('V','Cr'):0.045, ('V','Nb'):0.091, ('V','Mo'):-0.059,
    ('V','Hf'):0.034, ('V','Ta'):-0.111, ('V','W'):-0.061, ('V','Re'):-0.309,
    ('Cr','Y'):None, ('Cr','Zr'):0.004, ('Cr','Nb'):0.037, ('Cr','Mo'):0.106,
    ('Cr','Hf'):0.085, ('Cr','Ta'):0.060, ('Cr','W'):0.121, ('Cr','Re'):0.133,
    ('Y','Zr'):0.113, ('Y','Nb'):None, ('Y','Mo'):None, ('Y','Hf'):None,
    ('Y','Ta'):None, ('Y','W'):None, ('Y','Re'):-0.255, ('Zr','Nb'):0.111,
    ('Zr','Mo'):-0.139, ('Zr','Hf'):0.002, ('Zr','Ta'):0.153, ('Zr','W'):-0.140,
    ('Zr','Re'):-0.347, ('Nb','Mo'):-0.069, ('Nb','Hf'):0.114, ('Nb','Ta'):0.011,
    ('Nb','W'):0.027, ('Nb','Re'):-0.017, ('Mo','Hf'):-0.173, ('Mo','Ta'):-0.104,
    ('Mo','W'):-0.0, ('Mo','Re'):-0.029, ('Hf','Ta'):0.148, ('Hf','W'):-0.169,
    ('Hf','Re'):-0.409, ('Ta','W'):-0.028, ('Ta','Re'):-0.247, ('W','Re'):0.043
}


def main():
    inputs = ROOT / "analyses/descriptor_support/inputs"
    workbook = ROOT / "release_artifacts/descriptor_sources/Descriptors-2.xlsx"
    props = pd.read_excel(workbook, sheet_name="Sheet1").set_index("Binary Carbide").loc[list(REFERENCES)]
    props.index = props.index.str.extract(r"^([A-Z][a-z]?)", expand=False)
    pair_values = {pair: energy for pair, energy in binary_carbide_formation_energy.items()
                   if energy is not None}
    rows = []
    # The archived generator queries lexicographically sorted pairs against the original tuple keys.
    for order in range(5, 12):
        for metals in combinations(props.index, order):
            subset = props.loc[list(metals)]
            h = subset["Formation Energy/ eV per atom"].to_numpy(float)
            chi = subset["Electronegativity"].to_numpy(float)
            energies = [pair_values[pair] for pair in combinations(metals, 2)
                        if pair in pair_values]
            rows.append({"Composition": f"({''.join(metals)})C{order}",
                         "Average Formation Enthalpy": h.mean(), "Formation Gap": h.mean() - h.min(),
                         "Electronegativity Mismatch": chi.std(), "Carbon Affinity": h.max(),
                         "Minimum Carbide Melting Point": subset["Carbide Melting Point"].min(),
                         "Average Valence Count": subset["Valence e Count"].mean(),
                         "Carbide Formation Deviation Index": h.std(),
                         "Metastable Segregation Index": min(energies) if energies else np.median(list(pair_values.values()))})
    result = pd.DataFrame(rows).set_index("Composition")
    reference = pd.read_csv(inputs / "descriptor_inputs.csv", index_col="Composition")
    assert result.index.is_unique and set(result.index) == set(reference.index)
    # Compare with the precision of the published descriptor table.
    msi = "Metastable Segregation Index"
    reference = reference.loc[result.index, result.columns]
    np.testing.assert_allclose(result.drop(columns=msi), reference.drop(columns=msi), rtol=0, atol=1e-8)
    comparison = pd.DataFrame({"source_lookup_MSI": result[msi], "deposited_MSI": reference[msi]})
    comparison = comparison[~np.isclose(comparison.iloc[:, 0], comparison.iloc[:, 1], rtol=0, atol=1e-8)]
    output = ROOT / "screening/reproduced"
    output.mkdir(exist_ok=True)
    result.to_csv(output / "source_descriptor_reconstruction.csv")
    comparison.to_csv(output / "msi_differences.csv")
    print(f"{len(result)} compositions; seven descriptors verified. "
          f"MSI differs from the deposited input for {len(comparison)} compositions.")


if __name__ == "__main__":
    main()
