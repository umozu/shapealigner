"""Reading molecules in, writing poses out."""
from __future__ import annotations

from typing import List

from rdkit import Chem


def read_conformers(path: str) -> List[Chem.Mol]:
    """Read a multi-conformer SD file: one record per conformer, all the same molecule.

    Conformers are an input. Nothing here generates, embeds, minimizes or re-orders them,
    and every record in the file is used.

    Hydrogens are removed, because the aligner compares heavy atoms. A record whose atom
    count differs from the first is an error rather than something skipped quietly: it
    means the file holds more than one molecule, and pairings between different molecules
    would be meaningless.
    """
    mols = [Chem.RemoveAllHs(m)
            for m in Chem.SDMolSupplier(path, removeHs=False, sanitize=True)
            if m is not None]
    if not mols:
        raise ValueError(f"no readable molecule in {path}")
    n0 = mols[0].GetNumAtoms()
    odd = [i for i, m in enumerate(mols) if m.GetNumAtoms() != n0]
    if odd:
        raise ValueError(
            f"{path}: records {odd[:5]} have a different heavy-atom count from the "
            f"first ({n0}); an ensemble must be one molecule")
    return mols


def read_template(path: str) -> Chem.Mol:
    """Read the template molecule, taking the first record. Hydrogens are removed."""
    supplier = Chem.SDMolSupplier(path, removeHs=False, sanitize=True)
    for m in supplier:
        if m is not None:
            return Chem.RemoveAllHs(m)
    raise ValueError(f"no readable molecule in {path}")


def write_poses(path: str, reference: Chem.Mol, poses, scores=None) -> int:
    """Write poses to an SD file, one record each, carrying the score as a property.

    Connectivity comes from `reference` and only the coordinates change: a pose is the
    same molecule placed somewhere else.
    """
    writer = Chem.SDWriter(path)
    n = 0
    for k, pose in enumerate(poses):
        mol = Chem.Mol(reference)
        conf = mol.GetConformer(0)
        for i, (x, y, z) in enumerate(pose):
            conf.SetAtomPosition(i, (float(x), float(y), float(z)))
        if scores is not None:
            mol.SetProp("shape_and_color_score", f"{float(scores[k]):.6f}")
        writer.write(mol)
        n += 1
    writer.close()
    return n
