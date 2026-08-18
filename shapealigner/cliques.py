"""Enumerate the maximal cliques of the correspondence graph.

A clique is a set of atom pairings that are mutually compatible and cannot be extended,
and each one is a candidate correspondence. The pivot does not change which cliques are
found; it only shortens the search.

Node sets are held as integer bitmasks, bit k meaning node k is present, so intersection
and union are single machine instructions in the inner loop.
"""
from __future__ import annotations

import time


def enumerate_maximal_cliques(adjacency, n_nodes, clique_cap, deadline):
    """List every maximal clique, stopping early if a limit is reached.

    Two limits guard against pathological graphs: a cap on the number of cliques
    collected and a wall-clock deadline. Both are reported back; a run that hit either
    has not enumerated everything.

    The deadline is wall-clock, so a run that reaches it can return a different result on
    a different machine. It is the only respect in which the output is not a function of
    the inputs alone.
    """
    cliques = []
    full = (1 << n_nodes) - 1
    info = {"clique_cap_hit": False, "deadline_hit": False}

    def expand(R, P, X):
        # Cap tested before deadline, both before anything else, so a run stops at the
        # same point every time.
        if len(cliques) >= clique_cap:
            info["clique_cap_hit"] = True
            return
        if time.perf_counter() > deadline:
            info["deadline_hit"] = True
            return
        if P == 0 and X == 0:
            cliques.append(R)
            return

        # The pivot is the node adjacent to the most remaining candidates. Every maximal
        # clique contains the pivot or a node it is not adjacent to, so the rest can be
        # skipped without losing any clique.
        PX = P | X
        u = -1
        best = -1
        tmp = PX
        while tmp:
            b = tmp & (-tmp)
            v = b.bit_length() - 1
            tmp ^= b
            c = (P & adjacency[v]).bit_count()
            if c > best:
                best = c
                u = v

        cand = P & ~adjacency[u]
        while cand:
            b = cand & (-cand)
            v = b.bit_length() - 1
            cand ^= b
            expand(R | b, P & adjacency[v], X & adjacency[v])
            P &= ~b
            X |= b
            if len(cliques) >= clique_cap:
                info["clique_cap_hit"] = True
                return
            if time.perf_counter() > deadline:
                info["deadline_hit"] = True
                return

    t0 = time.perf_counter()
    expand(0, full, 0)
    info["n_cliques"] = len(cliques)
    info["elapsed_s"] = time.perf_counter() - t0
    return cliques, info


def clique_members(mask):
    """The node indices held in one clique's bitmask."""
    out = []
    while mask:
        b = mask & (-mask)
        out.append(b.bit_length() - 1)
        mask ^= b
    return out
