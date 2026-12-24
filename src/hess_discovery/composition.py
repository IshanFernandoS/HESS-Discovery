"""Candidate identities and enumeration in the original chemical domain."""
from itertools import combinations
import re
import pandas as pd
METALS = ("Cr", "Hf", "Mo", "Nb", "Re", "Sc", "Ta", "Ti", "V", "W", "Y", "Zr")
ORDERS = tuple(range(5, 12))

def canonical_composition(value):
    """Return the archived formula; bare (metals)C means equimolar monocarbide."""
    if isinstance(value, str):
        match = re.fullmatch(r"\(([A-Za-z, ]+)\)C(\d*)", value.strip())
        if not match:
            raise ValueError("Use an equimolar formula such as (HfNbTaTiZr)C5 or (Hf,Nb,Ta,Ti,Zr)C.")
        letters = match.group(1).replace(",", "").replace(" ", "")
        symbols = re.findall(r"[A-Z][a-z]?", letters)
        if "".join(symbols) != letters:
            raise ValueError("Invalid metal symbols.")
        if match.group(2) and int(match.group(2)) != len(symbols):
            raise ValueError("Only the archived equimolar monocarbide carbon convention is supported.")
    else:
        symbols = list(value)
    if len(symbols) != len(set(symbols)) or not set(symbols).issubset(METALS):
        raise ValueError("Metals must be distinct members of the original twelve-element domain.")
    if len(symbols) not in ORDERS:
        raise ValueError("Supported cation orders are five through eleven.")
    ordered = [element for element in METALS if element in symbols]
    return "(" + "".join(ordered) + ")C" + str(len(ordered))

def generate_candidates(elements=METALS, orders=ORDERS):
    """Enumerate equimolar carbides in the archived element and order sequence."""
    supplied = list(elements)
    if len(supplied) != len(set(supplied)) or not set(supplied).issubset(METALS):
        raise ValueError("Unsupported or repeated element.")
    orders = list(orders)
    if len(set(orders)) != len(orders) or any(n not in ORDERS for n in orders):
        raise ValueError("Provide distinct cation orders from five through eleven.")
    metals = [m for m in METALS if m in supplied]
    rows = [{"Composition": canonical_composition(c), "n_metals": n}
            for n in sorted(orders) for c in combinations(metals, n)]
    if not rows:
        raise ValueError("No candidates exist for these elements and orders.")
    return pd.DataFrame(rows)
