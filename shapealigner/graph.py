"""Build the admissible atom pairings and the edges between compatible ones.

A node is one pairing: query atom i with template atom a. A pairing is kept only if the
two atoms are alike enough, alike meaning a small distance between their feature vectors.

An edge joins two pairings that can both hold at once. Take pairings (i -> a) and
(j -> b). If both are correct then the distance from i to j inside the query must match
the distance from a to b inside the template, because a rigid motion does not stretch
anything. If the two distances agree to within the tolerance the pairings are compatible
and get an edge; otherwise they contradict each other and get none.
"""
from __future__ import annotations

import numpy as np
import torch

from .features import AtomFeaturizer


def chemical_distances(template_mol, query_mol, featurizer: AtomFeaturizer,
                       device: torch.device, dtype=torch.float32) -> torch.Tensor:
    """Squared distance between every query atom's features and every template atom's.

    Small means the two atoms are chemically similar. This is the only place the
    feature vectors are compared, and everything downstream sees just this matrix.
    """
    fq = torch.as_tensor(featurizer.chem_features(query_mol), device=device, dtype=dtype)
    ft = torch.as_tensor(featurizer.chem_features(template_mol), device=device, dtype=dtype)
    return torch.cdist(fq, ft, p=2.0) ** 2


def build_pairing_graph(q_coords, t_coords, chem_distance_sq, q_elements, t_elements,
                        likeness_cutoff, distance_tolerance, node_cap=400):
    """Build the correspondence graph.

    likeness_cutoff decides which pairings are admissible at all: raise it to admit less
    similar pairs, which grows the graph and slows enumeration. distance_tolerance
    decides which pairings are compatible, in Angstrom; raise it to tolerate more
    geometric slack, which makes cliques larger but looser.

    node_cap is a safety limit, not a modeling choice. If more pairings pass the cutoff
    than the cap allows, the closest ones are kept, and the cap is reported back so a
    caller can tell it fired.

    Returns the pairings, a weight for each, the edges as a bitmask per node, the node
    count, and a small report.
    """
    Nq, Nt = chem_distance_sq.shape
    chem = np.sqrt(np.maximum(chem_distance_sq, 0.0))

    candidates = []
    for i in range(Nq):
        si = q_elements[i]
        for a in range(Nt):
            # Elements must match outright. Feature likeness alone would let a carbon
            # pair with a nitrogen whenever everything else agreed, and no geometry
            # downstream can undo that.
            if si == t_elements[a] and chem[i, a] < likeness_cutoff:
                candidates.append((chem[i, a], i, a))
    n_candidates = len(candidates)

    capped = False
    if len(candidates) > node_cap:
        candidates.sort(key=lambda z: z[0])
        candidates = candidates[:node_cap]
        capped = True

    nodes = [(i, a) for (_, i, a) in candidates]
    M = len(nodes)
    if M == 0:
        return [], np.array([]), [], 0, {"n_nodes": 0, "n_candidates": n_candidates,
                                         "node_capped": capped, "sigma": None}

    # Each pairing carries a weight, closer pairings weighing more. The scale is the
    # median feature distance over the kept pairings rather than a fixed constant, so it
    # adapts to this pair of molecules. Weights only rank cliques against each other;
    # they do not enter the superposition, which is equal-weight.
    cd = np.array([chem[i, a] for (i, a) in nodes])
    sigma = float(np.median(cd)) if len(cd) else 1.0
    sigma = sigma if sigma > 1e-6 else 1.0
    weights = np.exp(-cd / sigma)

    Dq = np.linalg.norm(q_coords[:, None, :] - q_coords[None, :, :], axis=2)
    Dt = np.linalg.norm(t_coords[:, None, :] - t_coords[None, :, :], axis=2)

    adjacency = [0] * M
    for k in range(M):
        i, a = nodes[k]
        for l in range(k + 1, M):
            j, b = nodes[l]
            # One query atom cannot be two template atoms at once, and vice versa.
            if i == j or a == b:
                continue
            if abs(Dq[i, j] - Dt[a, b]) <= distance_tolerance:
                adjacency[k] |= (1 << l)
                adjacency[l] |= (1 << k)

    return nodes, weights, adjacency, M, {
        "n_nodes": M, "n_candidates": n_candidates, "node_capped": capped,
        "sigma": float(sigma), "median_chem": float(np.median(cd)),
    }
