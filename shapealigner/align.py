"""The aligner: given conformers of a query and one template, return placed poses.

The chain runs once, forwards, for each conformer:

  1. describe every atom by a feature vector         (features.py)
  2. list the admissible pairings and the pairs of
     pairings that agree geometrically               (graph.py)
  3. enumerate the maximal cliques                   (cliques.py)
  4. each clique gives one pose, in closed form      (superpose.py)
  5. score each pose on shape and color              (score.py)

The highest-scoring pose over all cliques of all conformers is returned. Nothing is
iterated: a pose is fixed by its clique, and scoring only ranks the candidates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch

from .chemistry import assign_color_features
from .cliques import clique_members, enumerate_maximal_cliques
from .features import AtomFeaturizer, FeatureWeights
from .graph import build_pairing_graph, chemical_distances
from .score import feature_positions, shape_and_color_score
from .superpose import apply_transform, centred_coordinates, kabsch


@dataclass
class Parameters:
    """Tunable parameters, with their defaults.

    Changing any of these changes the poses the aligner produces.
    """
    distance_tolerance: float = 1.0      # Angstrom, how closely matched pairs must agree
    likeness_cutoff: float = 1.5         # how chemically alike two atoms must be to pair
    min_clique_size: int = 4             # a match of fewer atoms does not fix a pose well
    cliques_per_conformer: int = 16      # kept per conformer, heaviest first
    node_cap: int = 400                  # safety limit on graph size
    clique_cap: int = 1_000_000          # safety limit on enumeration
    time_budget_s: float = 5.0           # per conformer, wall clock
    color_weight: float = 0.5           # color's share of the score
    weights: FeatureWeights = field(default_factory=FeatureWeights)


@dataclass
class Pose:
    """One candidate placement of one conformer."""
    coordinates: np.ndarray              # (N, 3) in the template's own frame
    score: float
    conformer_index: int
    clique_rank: int
    matched_pairs: List[tuple]           # (query atom, template atom)


@dataclass
class AlignmentResult:
    """What the aligner returns."""
    best: Optional[Pose]
    poses: List[Pose]
    per_conformer: List[dict]
    status: str = ""


def align(template_mol, conformers, params: Parameters | None = None,
          device: torch.device | None = None) -> AlignmentResult:
    """Align each conformer of the query onto the template and return the poses.

    template_mol is one RDKit molecule with coordinates. conformers is a list of RDKit
    molecules, each one conformer of the query. Hydrogens should already be removed;
    the aligner works on heavy atoms.
    """
    p = params or Parameters()
    dev = device or torch.device("cpu")
    dtype = torch.float32

    template_centre = np.asarray(
        template_mol.GetConformer(0).GetPositions(), dtype=np.float64).mean(axis=0)

    candidates: List[Pose] = []
    per_conformer: List[dict] = []

    for ci, conf in enumerate(conformers):
        t_coords, q_coords, t_elements, q_elements = centred_coordinates(template_mol, conf)

        featurizer = AtomFeaturizer([template_mol, conf], weights=p.weights)
        chem_sq = chemical_distances(template_mol, conf, featurizer, dev, dtype)

        query_xyz = torch.as_tensor(q_coords, device=dev, dtype=dtype)
        template_xyz = torch.as_tensor(t_coords, device=dev, dtype=dtype)

        Y = np.asarray(t_coords, float)
        template_A, template_channels = assign_color_features(template_mol)
        template_features = feature_positions(template_A, template_channels, Y)
        query_A, query_channels = assign_color_features(conf)

        nodes, weights, adjacency, n_nodes, graph_info = build_pairing_graph(
            np.asarray(q_coords, float), Y, chem_sq.cpu().numpy(),
            q_elements, t_elements,
            p.likeness_cutoff, p.distance_tolerance, node_cap=p.node_cap)

        clique_info = {"clique_cap_hit": False, "deadline_hit": False,
                       "n_cliques": 0, "elapsed_s": 0.0}
        if n_nodes > 0:
            cliques, clique_info = enumerate_maximal_cliques(
                adjacency, n_nodes, p.clique_cap,
                time.perf_counter() + p.time_budget_s)
            cliques = [c for c in cliques if c.bit_count() >= p.min_clique_size]
            # Heaviest first: the weight of a clique is the total closeness of its
            # pairings, and only the top cliques_per_conformer are posed.
            cliques.sort(key=lambda c: -float(weights[clique_members(c)].sum()))

            for rank, c in enumerate(cliques[:p.cliques_per_conformer]):
                members = clique_members(c)
                pairs = [nodes[k] for k in members]
                P = torch.zeros(chem_sq.shape, device=dev, dtype=dtype)
                for (i, a) in pairs:
                    P[i, a] = 1.0
                R, t = kabsch(query_xyz, template_xyz, P)
                posed = apply_transform(query_xyz, R, t).cpu().numpy()
                candidates.append(Pose(
                    coordinates=posed + template_centre,
                    score=shape_and_color_score(posed, Y, query_A, query_channels,
                                                 template_features, p.color_weight),
                    conformer_index=ci,
                    clique_rank=rank,
                    matched_pairs=[(int(i), int(a)) for i, a in pairs],
                ))

        per_conformer.append({
            "conformer_index": ci,
            "candidate_pairings": graph_info.get("n_candidates", 0),
            "nodes": n_nodes,
            "node_cap_hit": bool(graph_info.get("node_capped", False)),
            "cliques_found": int(clique_info.get("n_cliques", 0)),
            "clique_cap_hit": bool(clique_info.get("clique_cap_hit", False)),
            "time_budget_hit": bool(clique_info.get("deadline_hit", False)),
            "seconds": round(float(clique_info.get("elapsed_s", 0.0)), 5),
        })

    if not candidates:
        return AlignmentResult(best=None, poses=[], per_conformer=per_conformer,
                               status="no_clique")

    # max() keeps the first of any tie, and candidates were appended conformer by
    # conformer with cliques already ordered, so ties resolve the same way every run.
    best = max(candidates, key=lambda z: z.score)
    return AlignmentResult(best=best, poses=candidates, per_conformer=per_conformer)
