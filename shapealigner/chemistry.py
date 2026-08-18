"""Per-atom chemistry both molecules are described with.

Two things live here. Color features say which pharmacophoric role each atom plays:
donor, acceptor, aromatic, hydrophobe, charged. Van der Waals radii give each element
its size. Both depend only on the molecular graph and the element, never on where the
atoms sit, so they can be computed once per molecule.
"""
from __future__ import annotations

import os

import numpy as np
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures

# The five chemical roles an atom can be given. An atom may have none, one, or several.
N_CHANNELS = 5
CHANNEL_NAMES = ["HBD", "HBA", "aromatic", "hydrophobe", "charged"]

# RDKit's feature families are finer than these five roles; several map to the same one.
_FAMILY_TO_CHANNEL = {
    "Donor": 0, "Acceptor": 1, "Aromatic": 2,
    "Hydrophobe": 3, "LumpedHydrophobe": 3,
    "PosIonizable": 4, "NegIonizable": 4,
}

_FACTORY = None


def _factory():
    """RDKit's feature factory, built once and reused.

    Building it re-reads a definition file from disk, which is slow enough to matter
    when aligning thousands of pairs, so it is cached at module level.
    """
    global _FACTORY
    if _FACTORY is None:
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _FACTORY = ChemicalFeatures.BuildFeatureFactory(fdef)
    return _FACTORY


def assign_color_features(mol):
    """Find the color features in a molecule and which atoms carry each one.

    Returns two arrays. The first, A, has one row per feature found and one column per
    atom; a row spreads a weight of 1 evenly over the atoms making up that feature, so an
    aromatic ring of six atoms carries 1/6 at each. The second array says which of the
    five roles each row belongs to.

    Spreading the weight is what makes a benzene ring one aromatic feature rather than
    six, so ring-heavy molecules do not accumulate color overlap by size alone.
    """
    n = mol.GetNumAtoms()
    rows, chans = [], []
    for f in _factory().GetFeaturesForMol(mol):
        ch = _FAMILY_TO_CHANNEL.get(f.GetFamily())
        if ch is None:
            continue
        ids = list(f.GetAtomIds())
        if not ids:
            continue
        row = np.zeros(n, dtype=np.float32)
        row[ids] = 1.0 / len(ids)
        rows.append(row)
        chans.append(ch)
    if not rows:
        return np.zeros((0, n), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(rows, 0), np.asarray(chans, dtype=np.int64)


# Bondi van der Waals radii in Angstrom, by element symbol.
BONDI_VDW_RADII = {
    "H": 1.20, "He": 1.40, "Li": 1.82, "Be": 1.53, "B": 1.92, "C": 1.70, "N": 1.55,
    "O": 1.52, "F": 1.47, "Ne": 1.54, "Na": 2.27, "Mg": 1.73, "Al": 1.84, "Si": 2.10,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Ar": 1.88, "K": 2.75, "Ca": 2.31, "Ni": 1.63,
    "Cu": 1.40, "Zn": 1.39, "Ga": 1.87, "Ge": 2.11, "As": 1.85, "Se": 1.90,
    "Br": 1.85, "Kr": 2.02, "Rb": 3.03, "Sr": 2.49, "Pd": 1.63, "Ag": 1.72,
    "Cd": 1.58, "In": 1.93, "Sn": 2.17, "Sb": 2.06, "Te": 2.06, "I": 1.98, "Xe": 2.16,
}

# Used for any element not in the table above. Changing it only affects how unusual
# elements compare on size; it does not touch the common organic set.
DEFAULT_VDW = 1.70


def vdw_radius(element: str) -> float:
    """Van der Waals radius of one element, in Angstrom."""
    return BONDI_VDW_RADII.get(element.capitalize(), DEFAULT_VDW)


def vdw_radii_array(elements: list[str]) -> np.ndarray:
    """Van der Waals radii for a list of element symbols, in Angstrom."""
    return np.array([vdw_radius(e) for e in elements], dtype=np.float64)
