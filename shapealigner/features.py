"""Describe each atom as a short feature vector.

Two atoms are alike when their vectors are close, and that is what decides which query
atom may pair with which template atom. Nothing here uses coordinates, except through
the van der Waals radius, which depends only on the element.

Related numbers are grouped into blocks, and each block is multiplied by the square root
of its weight before the blocks are concatenated. The plain squared distance between two
finished vectors is then the weighted sum of the per-block squared distances, so no
special distance function is needed downstream.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdchem

from .chemistry import CHANNEL_NAMES, N_CHANNELS, assign_color_features, vdw_radii_array

_HYB = {
    rdchem.HybridizationType.SP: 0,
    rdchem.HybridizationType.SP2: 1,
    rdchem.HybridizationType.SP3: 2,
}
_N_HYB = 4  # SP, SP2, SP3, and one slot for everything else


def per_atom_color(mol: Chem.Mol, n_atoms: int) -> np.ndarray:
    """Which of the five color roles each atom takes part in, as a 0/1 table.

    assign_color_features works per feature, and a feature can span several atoms. This
    pushes that down to the atoms: an atom gets a 1 in every role it belongs to. Rows are
    not normalized, because only membership matters here.
    """
    M = np.zeros((n_atoms, N_CHANNELS), dtype=np.float32)
    try:
        A, chan_ids = assign_color_features(mol)
    except Exception:
        return M
    if A is None or A.shape[0] == 0:
        return M
    for r in range(A.shape[0]):
        atoms = np.nonzero(A[r] > 0)[0]
        M[atoms, int(chan_ids[r])] = 1.0
    return M


@dataclass
class FeatureWeights:
    """How much each block counts when deciding whether two atoms are alike.

    Element is weighted highest so that a carbon does not map cheaply onto an oxygen.
    Raising a weight makes that property harder to disagree on, which gives fewer
    admissible pairings and a smaller graph; lowering it does the reverse.

    The two continuous blocks, partial charge and radius, are divided by 0.3 first so
    they sit on the scale of the 0/1 blocks. Their effective weight on the squared
    distance is therefore w/0.09, not w, and the values below are not comparable between
    continuous and 0/1 blocks.
    """
    element: float = 2.0
    color: float = 1.0
    hybridization: float = 0.6
    aromatic_ring: float = 0.4
    degree: float = 0.3
    formal_charge: float = 0.5
    partial_charge: float = 0.5
    radius: float = 0.3


class AtomFeaturizer:
    """Builds comparable atom descriptions for a set of molecules.

    The molecules are featurized together because the element block is a one-hot over
    whichever elements appear, and those columns have to line up between query and
    template for a distance between them to mean anything.
    """

    def __init__(self, mols: Sequence[Chem.Mol], weights: FeatureWeights | None = None):
        self.weights = weights or FeatureWeights()
        zs = set()
        for m in mols:
            for a in m.GetAtoms():
                zs.add(a.GetAtomicNum())
        self.species: List[int] = sorted(zs)
        self._z_index = {z: i for i, z in enumerate(self.species)}

    def chem_features(self, mol: Chem.Mol) -> np.ndarray:
        """One row of numbers per atom, already scaled by the block weights."""
        n = mol.GetNumAtoms()
        w = self.weights
        elements = [a.GetSymbol() for a in mol.GetAtoms()]

        elem = np.zeros((n, len(self.species)), dtype=np.float32)
        hyb = np.zeros((n, _N_HYB), dtype=np.float32)
        misc = np.zeros((n, 2), dtype=np.float32)   # is aromatic, is in a ring
        deg = np.zeros((n, 1), dtype=np.float32)
        fchg = np.zeros((n, 1), dtype=np.float32)
        gast = np.zeros((n, 1), dtype=np.float32)

        # Gasteiger charges are computed on a copy: RDKit writes the result onto the
        # molecule as a property, and the caller's molecule is left unmodified.
        try:
            m_chg = Chem.Mol(mol)
            AllChem.ComputeGasteigerCharges(m_chg)
            gast_vals = [at.GetDoubleProp("_GasteigerCharge") for at in m_chg.GetAtoms()]
        except Exception:
            gast_vals = None

        for i, a in enumerate(mol.GetAtoms()):
            elem[i, self._z_index[a.GetAtomicNum()]] = 1.0
            hyb[i, _HYB.get(a.GetHybridization(), _N_HYB - 1)] = 1.0
            misc[i, 0] = 1.0 if a.GetIsAromatic() else 0.0
            misc[i, 1] = 1.0 if a.IsInRing() else 0.0
            deg[i, 0] = a.GetDegree() / 4.0
            fchg[i, 0] = a.GetFormalCharge()
            if gast_vals is not None:
                g = gast_vals[i]
                # A failed charge assignment can come back as NaN or absurdly large;
                # either would poison every distance involving this atom.
                gast[i, 0] = 0.0 if (g != g or abs(g) > 1e3) else g

        color = per_atom_color(mol, n)
        radius = (vdw_radii_array(elements).astype(np.float32)[:, None] - 1.7) / 0.3

        blocks = [
            np.sqrt(w.element) * elem,
            np.sqrt(w.color) * color,
            np.sqrt(w.hybridization) * hyb,
            np.sqrt(w.aromatic_ring) * misc,
            np.sqrt(w.degree) * deg,
            np.sqrt(w.formal_charge) * fchg,
            np.sqrt(w.partial_charge) * (gast / 0.3),
            np.sqrt(w.radius) * radius,
        ]
        return np.concatenate(blocks, axis=1).astype(np.float32)
