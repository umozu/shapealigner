"""SDF input and export. Keep raw and refined records distinct."""

import json
from pathlib import Path
import warnings

from rdkit import Chem

from .align import MAX_CONFORMERS


def load_inputs(template_path, ensemble_path):
    """Read the first template and first ten usable query records under J01 rules."""
    def supplier(path):
        return Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)

    first = next(iter(supplier(template_path)), None)
    if first is None:
        raise ValueError("Invalid first template record")
    queries = []
    for i, mol in enumerate(supplier(ensemble_path)):
        if mol is None:
            warnings.warn(f"Skipping unreadable query record {i}")
            continue
        mol = Chem.RemoveAllHs(mol)
        if queries and mol.GetNumAtoms() != queries[0].GetNumAtoms():
            warnings.warn(f"Skipping query record {i} with a different heavy-atom count")
            continue
        mol.SetIntProp("_CliqueSourceIndex", i)
        queries.append(mol)
        if len(queries) == MAX_CONFORMERS:
            break
    if not queries:
        raise ValueError("No usable query records")
    return Chem.RemoveAllHs(first), queries


def export(result, directory):
    """Write a new directory. Use xyz_6dp for historical rescoring."""
    trace = result.trace.copy()
    directory = Path(directory)
    directory.mkdir()
    if result.winner is not None:
        for role, xyz, value in (("raw", result.raw, trace["S_before"]),
                                 ("final", result.final, trace["S_after"])):
            mol = Chem.Mol(result.molecule)
            mol.GetConformer().SetPositions(xyz)
            fields = dict(role=role, mode=trace["mode"], status=trace["status"],
                          selected_conformer=trace["conformer"], clique_rank=trace["clique_rank"],
                          native_score=repr(value), xyz_6dp=" ".join(f"{x:.6f}" for x in xyz.ravel()))
            for key, value in fields.items():
                mol.SetProp(key, str(value))
            with Chem.SDWriter(str(directory / f"{role}.sdf")) as writer:
                writer.write(mol)
            trace[role + "_coordinates"] = xyz.tolist()
    with (directory / "trace.json").open("x") as out:
        json.dump(trace, out, indent=2, allow_nan=False)
