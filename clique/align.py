"""Generate candidates with cliques and Kabsch, rank once, refine one winner."""

from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from .chemistry import describe, distances, score
from .graph import kabsch, matches
from .refine import refine

MAX_CONFORMERS = 10


@dataclass
class Candidate:
    centered: np.ndarray  # float32 in the template-centroid frame
    score: float
    conformer: int
    rank: int
    pairs: list[tuple[int, int]]
    weight: float
    rotation: np.ndarray
    translation: np.ndarray


@dataclass
class Alignment:
    candidates: list[Candidate]
    winner: int | None
    raw: np.ndarray | None     # absolute coordinates
    final: np.ndarray | None   # absolute coordinates
    trace: dict
    molecule: Chem.Mol | None = None


def identity(mol):
    """Check indexed chemistry. Stereo tags inferred from 3D can vary by record."""
    atoms = tuple((a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(), a.GetTotalNumHs())
                  for a in mol.GetAtoms())
    bonds = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bonds.append((min(i, j), max(i, j), bond.GetBondType()))
    return atoms, tuple(sorted(bonds))


def stereo_tags(mol):
    return (tuple(a.GetChiralTag() for a in mol.GetAtoms()),
            tuple(b.GetStereo() for b in mol.GetBonds()))


def _coordinates(mol):
    if mol.GetNumConformers() != 1 or not mol.GetNumAtoms():
        raise ValueError("Provide a nonempty molecule with one coordinate set per record")
    xyz = mol.GetConformer().GetPositions()
    if not np.isfinite(xyz).all() or any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        raise ValueError("Provide finite heavy-atom coordinates")
    return xyz


def align(template, conformers, *, mode="j04"):
    """Place up to ten ordered heavy-atom RDKit records. v1 stops after ranking."""
    if mode not in ("j04", "v1"):
        raise ValueError("Expected j04 or v1")
    queries = list(conformers[:MAX_CONFORMERS])
    if not queries:
        raise ValueError("Empty conformer ensemble")
    reference = identity(queries[0])
    if any(identity(q) != reference for q in queries[1:]):
        raise ValueError("All conformers must have the same indexed atoms and bonds")

    xyz = _coordinates(template)
    center = xyz.mean(0)
    target = xyz - center
    species = sorted({a.GetAtomicNum() for m in (template, queries[0]) for a in m.GetAtoms()})
    template_info = describe(template, species)
    template_colors = template_info.colors(target)

    candidates, reports, descriptions = [], [], []
    for i, mol in enumerate(queries):
        xyz = _coordinates(mol)
        source = xyz - xyz.mean(0)
        query = describe(mol, species)
        descriptions.append(query)
        hits, stats = matches(source, target, query.elements, template_info.elements,
                              distances(query, template_info))
        reports.append(dict(stats, charge_fallback=query.charge_fallback))
        for rank, (pairs, weight) in enumerate(hits):
            placed, rotation, translation = kabsch(source, target, pairs)
            value = score(placed, target, query, template_colors)
            if not np.isfinite(value):
                raise FloatingPointError("Nonfinite candidate score")
            candidates.append(Candidate(placed, value, i, rank, pairs, weight, rotation, translation))

    trace = dict(mode=mode, n_conf=len(queries), n_cand=len(candidates), per_conformer=reports,
                 template_centroid=center.tolist(), template_charge_fallback=template_info.charge_fallback,
                 stereo_tags_vary=len({stereo_tags(q) for q in queries}) > 1,
                 deadline_hit=any(r["time_budget_hit"] for r in reports), optimizer=None)
    if not candidates:
        trace["status"] = "no_clique"
        return Alignment([], None, None, None, trace)

    # max keeps the first tie in conformer order, then stable clique rank.
    winner = max(range(len(candidates)), key=lambda i: candidates[i].score)
    best = candidates[winner]
    molecule = Chem.Mol(queries[best.conformer])
    if molecule.HasProp("_CliqueSourceIndex"):
        trace["source_record"] = molecule.GetIntProp("_CliqueSourceIndex")
    raw = best.centered + center
    trace.update(status="ok", selected=winner, conformer=best.conformer, clique_rank=best.rank,
                 matched_pairs=best.pairs, clique_weight=best.weight, rotation32=best.rotation.tolist(),
                 translation32=best.translation.tolist(), S_before=best.score, S_after=best.score)
    if mode == "v1":
        return Alignment(candidates, winner, raw, raw.copy(), trace, molecule)

    def objective(placed):
        return score(placed, target, descriptions[best.conformer], template_colors)

    final, details = refine(best.centered, objective)
    trace.update(details)
    return Alignment(candidates, winner, raw, final + center, trace, molecule)
