"""Rigid atom correspondences, maximal cliques and equal-weight proper rotations."""

import time

import numpy as np
import torch


NODE_CAP = 400
CLIQUE_CAP = 1_000_000
TIME_BUDGET_S = 5.0
MIN_CLIQUE_SIZE = 4
CLIQUE_LIMIT = 16
LIKENESS_CUTOFF = 1.5
DISTANCE_TOLERANCE = 1.0  # Å


def _indices(mask):
    """Enumerate set bits in increasing vertex order."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _adjacency(query_xyz, template_xyz, nodes):
    def distances(x):
        return np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)

    dq, dt = distances(query_xyz), distances(template_xyz)
    neighbors = [0] * len(nodes)
    for u, (i, a) in enumerate(nodes):
        for v in range(u + 1, len(nodes)):
            j, b = nodes[v]
            # Edges enforce a partial injection and a pairwise distance bound.
            if i != j and a != b and abs(dq[i, j] - dt[a, b]) <= DISTANCE_TOLERANCE:
                neighbors[u] |= 1 << v
                neighbors[v] |= 1 << u
    return neighbors


def _maximal_cliques(neighbors):
    """Pivoted Bron–Kerbosch. Limits apply before the minimum-size filter."""
    cliques = []
    cap_hit = deadline_hit = False
    deadline = time.perf_counter() + TIME_BUDGET_S

    def stopped():
        nonlocal cap_hit, deadline_hit
        if len(cliques) >= CLIQUE_CAP:
            cap_hit = True
            return True
        if time.perf_counter() > deadline:
            deadline_hit = True
            return True
        return False

    def expand(chosen, possible, excluded):
        if stopped():
            return
        if not (possible | excluded):
            cliques.append(chosen)
            return

        # The first maximum breaks pivot ties in increasing vertex order.
        pivot = max(_indices(possible | excluded),
                    key=lambda v: (possible & neighbors[v]).bit_count())
        for v in _indices(possible & ~neighbors[pivot]):
            bit = 1 << v
            expand(chosen | bit, possible & neighbors[v], excluded & neighbors[v])
            possible &= ~bit
            excluded |= bit
            if stopped():
                return

    expand(0, (1 << len(neighbors)) - 1, 0)
    return cliques, cap_hit, deadline_hit


def matches(query_xyz, template_xyz, query_elements, template_elements, distances):
    """Return ranked (atom pairs, weight) and search statistics for one conformer.

    Coordinates are centered float64 arrays in Å. The input chemical distances
    are float32 Euclidean distances, with the query atom on the first axis.
    """
    candidates = [(distances[i, a], i, a)
                  for i, q in enumerate(query_elements)
                  for a, t in enumerate(template_elements)
                  if q == t and distances[i, a] < LIKENESS_CUTOFF]
    count = len(candidates)
    if count > NODE_CAP:
        # Only capped graphs change vertex order. Equal distances stay row-major.
        candidates.sort(key=lambda item: item[0])
        candidates = candidates[:NODE_CAP]
    stats = dict(candidate_pairings=count, nodes=len(candidates), node_cap_hit=count > NODE_CAP,
                 cliques_found=0, cliques_min_size=0, clique_cap_hit=False,
                 time_budget_hit=False, sigma=None)
    if not candidates:
        return [], stats

    nodes = [(i, a) for _, i, a in candidates]
    d = np.array([distance for distance, _, _ in candidates])
    sigma = float(np.median(d))
    sigma = sigma if sigma > 1e-6 else 1.0
    weights = np.exp(-d / sigma)

    neighbors = _adjacency(query_xyz, template_xyz, nodes)
    cliques, capped, timed_out = _maximal_cliques(neighbors)
    ranked = []
    for mask in cliques:
        if mask.bit_count() >= MIN_CLIQUE_SIZE:
            members = list(_indices(mask))
            ranked.append((mask, float(weights[members].sum())))
    stats.update(sigma=sigma, cliques_found=len(cliques), cliques_min_size=len(ranked),
                 clique_cap_hit=capped, time_budget_hit=timed_out)
    ranked.sort(key=lambda item: -item[1])  # retain enumeration order on ties
    hits = [([nodes[v] for v in _indices(mask)], weight)
            for mask, weight in ranked[:CLIQUE_LIMIT]]
    return hits, stats


def kabsch(query_xyz, template_xyz, pairs):
    """Fit matched atoms and return (X @ R.T + t, R, t) as float32 arrays."""
    x = torch.as_tensor(query_xyz, dtype=torch.float32, device="cpu")
    y = torch.as_tensor(template_xyz, dtype=torch.float32, device="cpu")
    p = torch.zeros((len(x), len(y)), dtype=x.dtype, device=x.device)
    for i, a in pairs:
        p[i, a] = 1.0
    n = p.sum()
    if n < 1e-9:
        r = torch.eye(3, dtype=x.dtype, device=x.device)
        t = torch.zeros(3, dtype=x.dtype, device=x.device)
    else:
        # Keep R0's dense products and reduction order for float32 parity.
        mx = (p.sum(dim=1)[:, None] * x).sum(dim=0) / n
        my = (p.sum(dim=0)[:, None] * y).sum(dim=0) / n
        h = (x - mx).t() @ p @ (y - my)
        u, _, vh = torch.linalg.svd(h)
        v = vh.t()
        sign = torch.sign(torch.det(v @ u.t()))
        one = torch.ones((), dtype=x.dtype, device=x.device)
        r = v @ torch.diag(torch.stack([one, one, sign])) @ u.t()
        t = my - r @ mx
    posed = x @ r.t() + t
    return posed.numpy(), r.numpy(), t.numpy()
