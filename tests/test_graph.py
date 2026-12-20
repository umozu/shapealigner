"""Independent small-graph and rigid-geometry checks for the R1 defaults."""

from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

from clique.graph import _maximal_cliques, kabsch, matches


class Search(unittest.TestCase):
    def test_every_graph_through_five_vertices(self):
        for n in range(1, 6):
            edges = list(combinations(range(n), 2))
            for code in range(1 << len(edges)):
                adj = [0] * n
                for k, (i, j) in enumerate(edges):
                    if code & (1 << k):
                        adj[i] |= 1 << j
                        adj[j] |= 1 << i
                # Exhaust all nonempty subsets and check maximality directly.
                expected = []
                for mask in range(1, 1 << n):
                    inside = [i for i in range(n) if mask & (1 << i)]
                    if not all(adj[i] & (1 << j) for i, j in combinations(inside, 2)):
                        continue
                    if not any((adj[i] & mask) == mask for i in range(n)):
                        expected.append(mask)
                found, capped, timed_out = _maximal_cliques(adj)
                self.assertFalse(capped or timed_out)
                self.assertCountEqual(found, expected, (n, code))

    def setUp(self):
        self.xyz = np.zeros((4, 3))
        self.elements = ["C", "N", "O", "S"]
        self.d = np.zeros((4, 4), dtype=np.float32)
        self.identity = [(i, i) for i in range(4)]

    def search(self, template):
        return matches(self.xyz, template, self.elements, self.elements, self.d)

    def test_strict_chemical_and_inclusive_geometric_boundaries(self):
        y = self.xyz.copy()
        y[0, 0] = 1.0
        hits, stats = self.search(y)
        self.assertEqual(hits, [(self.identity, 4.0)])
        self.assertEqual(stats["sigma"], 1.0)
        self.assertEqual(stats["nodes"], 4)
        y[0, 0] = np.nextafter(1.0, 2.0)
        self.assertEqual(self.search(y)[0], [])
        self.d[0, 0] = 1.5
        self.assertEqual(self.search(self.xyz)[1]["nodes"], 3)
        self.d[0, 0] = np.nextafter(np.float32(1.5), np.float32(0))
        self.assertEqual(self.search(self.xyz)[1]["nodes"], 4)
        self.d.fill(1.5)
        hits, stats = self.search(self.xyz)
        self.assertEqual(hits, [])
        self.assertEqual(stats["cliques_found"], 0)
        self.assertIsNone(stats["sigma"])

    def test_stable_ties_and_node_cap(self):
        template = ["C"] * 17 + self.elements[1:]
        y = np.zeros((20, 3))
        d = np.zeros((4, 20), dtype=np.float32)
        hits, stats = matches(self.xyz, y, self.elements, template, d)
        self.assertEqual(stats["cliques_min_size"], 17)
        tail = [(1, 17), (2, 18), (3, 19)]
        self.assertEqual(hits, [([(0, i)] + tail, 4.0) for i in range(16)])
        d[0, :17] = 0.5
        with patch("clique.graph.NODE_CAP", 4):
            hits, stats = matches(self.xyz, y, self.elements, template, d)
        self.assertTrue(stats["node_cap_hit"])
        self.assertEqual((stats["candidate_pairings"], stats["nodes"]), (20, 4))
        self.assertEqual(hits[0][0], tail + [(0, 0)])

    def test_caps_precede_size_filter_and_deadline_is_reported(self):
        with patch("clique.graph.CLIQUE_CAP", 1):
            self.assertTrue(self.search(self.xyz)[1]["clique_cap_hit"])
            y = self.xyz.copy()
            y[0, 0] = 2.0
            hits, stats = self.search(y)
            self.assertEqual(hits, [])
            self.assertTrue(stats["clique_cap_hit"])
            self.assertEqual((stats["cliques_found"], stats["cliques_min_size"]), (1, 0))
        with patch("clique.graph.time.perf_counter", side_effect=[0.0, 6.0]):
            hits, stats = self.search(self.xyz)
        self.assertEqual(hits, [])
        self.assertTrue(stats["time_budget_hit"])
        self.assertFalse(stats["clique_cap_hit"])


class Geometry(unittest.TestCase):
    def test_partial_permuted_fit_moves_unmatched_atoms_too(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.], [4., 5., 6.]])
        x -= x.mean(0)
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        y = x[[2, 0, 3, 1]] @ rotation.T
        shift = -y.mean(0)
        y += shift
        posed, r, t = kabsch(x, y, [(0, 1), (1, 3), (2, 0), (3, 2)])
        for a in (posed, r, t):
            self.assertEqual(a.dtype, np.float32)
        np.testing.assert_allclose(r, rotation, atol=2e-6)
        np.testing.assert_allclose(t, shift, atol=2e-6)
        np.testing.assert_allclose(posed, x @ rotation.T + shift, atol=5e-6)

    def test_mirror_is_a_clique_but_not_a_proper_rigid_fit(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
        x -= x.mean(0)
        y = x * [-1, 1, 1]
        atoms = ["C", "N", "O", "S"]
        hits, _ = matches(x, y, atoms, atoms, np.zeros((4, 4), dtype=np.float32))
        self.assertEqual(len(hits), 1)
        posed, r, _ = kabsch(x, y, hits[0][0])
        self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=5)
        s_min = np.linalg.svd(x.T @ y, compute_uv=False)[-1]
        self.assertGreater(s_min, 0.0)
        self.assertAlmostEqual(float(((posed - y) ** 2).sum()), 4 * s_min, places=5)


if __name__ == "__main__":
    unittest.main()
