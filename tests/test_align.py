"""Small self-contained examples. No deposit and no benchmark package needed."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from rdkit import Chem
from scipy.spatial.distance import pdist

from clique import align, export, load_inputs
from clique.__main__ import main
from clique.refine import refine


def molecule(smiles="CNOS", shift=0.0):
    m = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, xyz in enumerate([(0., 0., 0.), (1.4, 0., 0.), (2., 1., 0.), (3., 1.5, 1.)][:m.GetNumAtoms()]):
        conf.SetAtomPosition(i, tuple(x + shift for x in xyz))
    m.AddConformer(conf)
    return m


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_tied_candidates_first_max_and_rigid_only(self):
        q = molecule()
        x = q.GetConformer().GetPositions()
        template = molecule(shift=3.0)
        r = align(template, [q] * 11)
        raw = align(template, [q], mode="v1")
        self.assertEqual(len(r.candidates), 10)
        self.assertEqual(r.winner, 0)
        np.testing.assert_array_equal(r.raw, raw.final)
        np.testing.assert_array_equal(q.GetConformer().GetPositions(), x)
        np.testing.assert_allclose(pdist(r.raw), pdist(r.final), rtol=0, atol=1e-12)
        self.assertEqual(r.trace["matched_pairs"], [(i, i) for i in range(4)])
        self.assertIsNone(raw.trace["optimizer"])
        self.assertTrue(r.trace["fun_equals_minus_S_after"])

    def test_no_clique(self):
        result = align(molecule(), [molecule("CCO")])
        self.assertIsNone(result.raw)
        self.assertIsNone(result.final)
        self.assertEqual(result.trace["status"], "no_clique")
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "out"
            export(result, d)
            self.assertEqual(list(d.iterdir()), [d / "trace.json"])
            with self.assertRaises(FileExistsError):
                export(result, d)

    def test_input_validation(self):
        q = molecule()
        with self.assertRaisesRegex(ValueError, "indexed"):
            align(q, [q, Chem.RenumberAtoms(q, [1, 0, 2, 3])])
        with self.assertRaisesRegex(ValueError, "indexed"):
            align(q, [molecule("CCCC"), molecule("C1CCC1")])
        with self.assertRaises(ValueError):
            align(q, [])
        with self.assertRaises(ValueError):
            align(q, [q], mode="other")
        bad = molecule()
        bad.GetConformer().SetAtomPosition(0, (np.nan, 0., 0.))
        with self.assertRaisesRegex(ValueError, "finite"):
            align(q, [bad])

    def test_sdf_round_trip_and_skipped_record(self):
        with TemporaryDirectory() as tmp:
            td = Path(tmp)
            t, q, out = td / "template.sdf", td / "query.sdf", td / "result"
            with Chem.SDWriter(str(t)) as writer:
                writer.write(molecule(shift=4.0))
            with Chem.SDWriter(str(q)) as writer:
                writer.write(molecule())
                writer.write(molecule("CCO"))
                writer.write(molecule())
            with self.assertWarnsRegex(UserWarning, "record 1"):
                template, queries = load_inputs(t, q)
            self.assertEqual([m.GetIntProp("_CliqueSourceIndex") for m in queries], [0, 2])
            expected = align(template, queries)
            with self.assertWarns(UserWarning), contextlib.redirect_stdout(io.StringIO()):
                code = main(["--template", str(t), "--conformers", str(q), "--out", str(out)])
            self.assertEqual(code, 0)
            trace = json.loads((out / "trace.json").read_text())
            self.assertEqual(trace["source_record"], 0)
            for role, xyz in (("raw", expected.raw), ("final", expected.final)):
                np.testing.assert_array_equal(trace[role + "_coordinates"], xyz)
                sd = Chem.SDMolSupplier(str(out / f"{role}.sdf"), removeHs=False)
                self.assertEqual(len(sd), 1)
                mol = sd[0]
                self.assertEqual(mol.GetProp("role"), role)
                self.assertEqual(mol.GetProp("xyz_6dp"), " ".join(f"{v:.6f}" for v in xyz.ravel()))
                np.testing.assert_allclose(mol.GetConformer().GetPositions(), xyz, rtol=0, atol=5.01e-5)

    def test_zero_gradient(self):
        x = np.arange(12, dtype=np.float32).reshape(4, 3)
        y, trace = refine(x, lambda z: 0.5)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(y.dtype, np.float64)
        self.assertEqual((trace["dS"], trace["nit"]), (0., 0))

    def test_nonconvergence_and_invalid_results(self):
        x = np.arange(12, dtype=float).reshape(4, 3)
        fit = SimpleNamespace(x=np.array([0., 0., 0., 1., 0., 0.]), fun=-0.5, success=False,
                              message="synthetic limit", nit=1, nfev=7)
        with patch("clique.refine.minimize", return_value=fit):
            y, trace = refine(x, lambda z: 0.5)
            self.assertEqual(trace["status"], "nonconverged")
            np.testing.assert_array_equal(y, x + [1., 0., 0.])
            fit.fun = np.nan
            with self.assertRaises(FloatingPointError):
                refine(x, lambda z: 0.5)
            with self.assertRaises(FloatingPointError):
                refine(x, lambda z: np.nan)
