"""Atom features for clique matching and Gaussian overlap for pose scoring."""
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures, rdchem


# Donor, acceptor, aromatic, hydrophobic and charged, in scoring order.
_CHANNEL = {
    "Donor": 0, "Acceptor": 1, "Aromatic": 2,
    "Hydrophobe": 3, "LumpedHydrophobe": 3,
    "PosIonizable": 4, "NegIonizable": 4,
}
_HYBRID = {rdchem.HybridizationType.SP: 0, rdchem.HybridizationType.SP2: 1,
           rdchem.HybridizationType.SP3: 2}
_RADII = {
    "H": 1.20, "He": 1.40, "Li": 1.82, "Be": 1.53, "B": 1.92, "C": 1.70, "N": 1.55,
    "O": 1.52, "F": 1.47, "Ne": 1.54, "Na": 2.27, "Mg": 1.73, "Al": 1.84, "Si": 2.10,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Ar": 1.88, "K": 2.75, "Ca": 2.31, "Ni": 1.63,
    "Cu": 1.40, "Zn": 1.39, "Ga": 1.87, "Ge": 2.11, "As": 1.85, "Se": 1.90,
    "Br": 1.85, "Kr": 2.02, "Rb": 3.03, "Sr": 2.49, "Pd": 1.63, "Ag": 1.72,
    "Cd": 1.58, "In": 1.93, "Sn": 2.17, "Sb": 2.06, "Te": 2.06, "I": 1.98, "Xe": 2.16,
}


@dataclass
class Description:
    features: np.ndarray
    elements: list[str]
    charge_fallback: bool
    weights: np.ndarray
    channels: np.ndarray

    def colors(self, xyz):
        """Place each color feature at the centroid of its participating atoms."""
        if not len(self.channels):
            return [np.zeros((0, 3)) for _ in range(5)]
        positions = self.weights @ xyz
        return [positions[self.channels == c] for c in range(5)]


@cache
def _factory():
    path = Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"
    return ChemicalFeatures.BuildFeatureFactory(str(path))


def _colors(mol):
    """Matching uses binary membership. Scoring uses one point per feature."""
    n = mol.GetNumAtoms()
    membership = np.zeros((n, 5), dtype=np.float32)
    rows, channels = [], []
    for feature in _factory().GetFeaturesForMol(mol):
        channel = _CHANNEL.get(feature.GetFamily())
        atoms = list(feature.GetAtomIds())
        if channel is None or not atoms:
            continue
        membership[atoms, channel] = 1.0
        row = np.zeros(n, dtype=np.float32)
        row[atoms] = 1.0 / len(atoms)
        rows.append(row)
        channels.append(channel)
    weights = np.stack(rows) if rows else np.zeros((0, n), dtype=np.float32)
    return membership, weights, np.asarray(channels, dtype=np.int64)


def _charges(mol):
    """Zero all charges on assignment failure, or just the invalid entries."""
    charges = np.zeros((mol.GetNumAtoms(), 1), dtype=np.float32)
    try:
        copy = Chem.Mol(mol)
        AllChem.ComputeGasteigerCharges(copy)
        values = [a.GetDoubleProp("_GasteigerCharge") for a in copy.GetAtoms()]
    except Exception:
        return charges, True
    fallback = False
    for i, value in enumerate(values):
        if abs(value) <= 1e3:  # Also rejects NaN and infinity.
            charges[i, 0] = value
        else:
            fallback = True
    return charges, fallback


def describe(mol, species):
    """Use the same sorted list of atomic numbers for both molecules."""
    n = mol.GetNumAtoms()
    column = {z: i for i, z in enumerate(species)}
    elements = [atom.GetSymbol() for atom in mol.GetAtoms()]
    element = np.zeros((n, len(species)), dtype=np.float32)
    hybrid = np.zeros((n, 4), dtype=np.float32)
    rings = np.zeros((n, 2), dtype=np.float32)
    degree = np.zeros((n, 1), dtype=np.float32)
    formal = np.zeros((n, 1), dtype=np.float32)
    for i, atom in enumerate(mol.GetAtoms()):
        element[i, column[atom.GetAtomicNum()]] = 1.0
        hybrid[i, _HYBRID.get(atom.GetHybridization(), 3)] = 1.0
        rings[i] = atom.GetIsAromatic(), atom.IsInRing()
        degree[i, 0] = atom.GetDegree() / 4.0
        formal[i, 0] = atom.GetFormalCharge()

    partial, fallback = _charges(mol)
    membership, weights, channels = _colors(mol)
    radius = np.array([_RADII.get(e, 1.70) for e in elements], dtype=np.float32)[:, None]
    # Square roots make squared Euclidean distance a weighted sum over blocks.
    blocks = [
        np.sqrt(2.0) * element,
        np.sqrt(1.0) * membership,
        np.sqrt(0.6) * hybrid,
        np.sqrt(0.4) * rings,
        np.sqrt(0.3) * degree,
        np.sqrt(0.5) * formal,
        np.sqrt(0.5) * (partial / 0.3),
        np.sqrt(0.3) * ((radius - 1.7) / 0.3),
    ]
    features = np.concatenate(blocks, axis=1).astype(np.float32)
    return Description(features, elements, fallback, weights, channels)


def distances(query, template):
    """Rows are query atoms. Preserve the original float32 rounding at the cutoff."""
    q = torch.from_numpy(query.features)
    t = torch.from_numpy(template.features)
    squared = (torch.cdist(q, t, p=2.0) ** 2).numpy()
    return np.sqrt(np.maximum(squared, 0.0))


def _tanimoto(p, q, alpha):
    def overlap(x, y):
        d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
        return float(np.exp(-0.5 * alpha * d2).sum())

    cross = overlap(p, q)
    return cross / (overlap(p, p) + overlap(q, q) - cross + 1e-12)


def score(xyz, template_xyz, query, template_colors):
    """Score a float32 candidate or a float64 refinement in the same frame."""
    shape = _tanimoto(xyz, template_xyz, 2.41799 / 1.7**2)
    shared = [
        _tanimoto(q, t, 2.41799 / 1.0**2)
        for q, t in zip(query.colors(xyz), template_colors)
        if len(q) and len(t)
    ]
    color = float(np.mean(shared)) if shared else 0.0
    return float(shape + 0.5 * color)
