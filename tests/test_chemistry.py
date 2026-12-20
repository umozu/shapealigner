import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from clique.chemistry import describe, distances, score


class ChemistryTests(unittest.TestCase):
    def test_joint_element_columns_and_distances(self):
        mol = Chem.MolFromSmiles("CO")
        query = describe(mol, [6, 8])
        template = describe(Chem.MolFromSmiles("C"), [6, 8])
        self.assertEqual(query.elements, ["C", "O"])
        self.assertEqual(query.features.dtype, np.float32)
        self.assertEqual(query.features.shape, (2, 17))
        np.testing.assert_array_equal(query.features[:, :2], np.eye(2, dtype=np.float32) * np.float32(np.sqrt(2)))
        self.assertFalse(query.charge_fallback)
        self.assertFalse(any(a.HasProp("_GasteigerCharge") for a in mol.GetAtoms()))
        d = distances(query, template)
        self.assertEqual(d.dtype, np.float32)
        self.assertEqual(d.shape, (2, 1))
        np.testing.assert_allclose(d[:, 0], np.linalg.norm(query.features - template.features, axis=1), rtol=1e-6)

    def test_aromatic_membership_and_centroid(self):
        ring = describe(Chem.MolFromSmiles("c1ccccc1"), [6])
        np.testing.assert_array_equal(ring.features[:, 3], np.ones(6))
        for dtype in (np.float32, np.float64):
            xyz = np.arange(18, dtype=dtype).reshape(6, 3)
            colors = ring.colors(xyz)
            self.assertEqual(len(colors), 5)
            self.assertEqual(colors[2].dtype, dtype)
            self.assertEqual(colors[2].shape, (1, 3))
            np.testing.assert_allclose(colors[2][0], xyz.mean(0), rtol=1e-6)

    def test_charge_fallback(self):
        mol = Chem.MolFromSmiles("CCO")
        with patch("clique.chemistry.AllChem.ComputeGasteigerCharges", side_effect=RuntimeError):
            failed = describe(mol, [6, 8])
        self.assertTrue(failed.charge_fallback)
        np.testing.assert_array_equal(failed.features[:, -2], np.zeros(3))

        def assign(copy):
            for atom, value in zip(copy.GetAtoms(), [float("nan"), -1001.0, 0.3]):
                atom.SetDoubleProp("_GasteigerCharge", value)

        with patch("clique.chemistry.AllChem.ComputeGasteigerCharges", side_effect=assign):
            partial = describe(mol, [6, 8])
        self.assertTrue(partial.charge_fallback)
        np.testing.assert_allclose(partial.features[:, -2], [0, 0, np.sqrt(0.5)])

    def test_only_shared_roles_contribute(self):
        query = describe(Chem.MolFromSmiles("c1ccccc1"), [6])
        xyz = np.arange(18, dtype=np.float32).reshape(6, 3)
        template = xyz.astype(np.float64)
        colors = [np.empty((0, 3)) for _ in range(5)]
        shape = score(xyz, template, query, colors)
        colors[2] = query.colors(xyz)[2].astype(np.float64)
        self.assertEqual(score(xyz, template, query, colors), shape + 0.5 / (1.0 + 1e-12))

    def test_single_atom_shape_without_color(self):
        query = describe(Chem.MolFromSmiles("[He]"), [2])
        xyz = np.zeros((1, 3), dtype=np.float32)
        template = np.array([[1.0, 0.0, 0.0]])
        colors = query.colors(template)
        self.assertTrue(all(c.shape == (0, 3) for c in colors))
        overlap = float(np.exp(-0.5 * (2.41799 / 1.7**2)))
        self.assertAlmostEqual(score(xyz, template, query, colors), overlap / (2 - overlap + 1e-12))
