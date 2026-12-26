import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_workflow import (
    BackboneEnsemble, sample_freely_jointed_backbone, sample_uniform_backbone,
    stratified_backbone_prior,
)


class BackboneTests(unittest.TestCase):
    def test_freely_jointed_bond_length_and_hard_core(self):
        rng = np.random.default_rng(3)
        x = sample_freely_jointed_backbone(8, 9, rng, bond_length=0.5, hard_core=0.30)
        self.assertEqual(x.shape, (8, 9, 3))
        np.testing.assert_allclose(x[:, 0], 0.0)
        np.testing.assert_allclose(np.linalg.norm(np.diff(x, axis=1), axis=-1), 0.5)
        for conf in x:
            for i in range(len(conf)):
                for j in range(i + 2, len(conf)):
                    self.assertGreaterEqual(np.linalg.norm(conf[i] - conf[j]), 0.30 - 1e-12)

    def test_backbone_sampler_reproducible(self):
        a = sample_freely_jointed_backbone(5, 7, np.random.default_rng(42), bond_length=0.4, hard_core=0.25)
        b = sample_freely_jointed_backbone(5, 7, np.random.default_rng(42), bond_length=0.4, hard_core=0.25)
        c = sample_freely_jointed_backbone(5, 7, np.random.default_rng(43), bond_length=0.4, hard_core=0.25)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_uniform_ensemble_contract(self):
        bb = sample_uniform_backbone(12, 8, np.array([0, 2, 4, 7]), np.random.default_rng(5),
                                     bond_length=0.5, hard_core=0.28)
        self.assertEqual(bb.coords.shape, (12, 8, 3))
        self.assertEqual(bb.anchors.shape, (12, 4, 3))
        self.assertEqual(bb.n_conformers, 12)
        self.assertEqual(bb.n_sites, 4)
        self.assertAlmostEqual(float(bb.prior.sum()), 1.0)
        np.testing.assert_allclose(bb.prior, 1.0 / 12)
        np.testing.assert_array_equal(bb.anchors[:, 1], bb.coords[:, 2])

    def test_ensemble_rejects_bad_priors_or_anchors(self):
        coords = np.zeros((3, 4, 3))
        with self.assertRaises(ValueError):
            BackboneEnsemble(coords, np.array([0, 1]), np.array([0.5, 0.5]))  # wrong prior length
        with self.assertRaises(ValueError):
            BackboneEnsemble(coords, np.array([0, 1]), np.array([0.5, -0.5, 0.0]))  # negative
        with self.assertRaises(ValueError):
            BackboneEnsemble(coords, np.array([0, 9]), np.full(3, 1 / 3))  # anchor out of range
        with self.assertRaises(ValueError):
            BackboneEnsemble(coords, np.array([0, 1]), np.zeros(3))  # no positive mass

    def test_stratified_prior_is_per_conformer_and_matches_seen(self):
        bb, meta = stratified_backbone_prior(
            [2, 2], [0.45], 8, np.array([0, 2, 4]), measurement_pair=(0, 2),
            rng=np.random.default_rng(1), batch_size=256,
            bond_length=0.4, hard_core=0.25,
        )
        self.assertEqual(len(bb.coords), 4)
        self.assertAlmostEqual(float(bb.prior.sum()), 1.0)
        self.assertEqual(int(meta["seen"].sum()), meta["raw_draws"])
        np.testing.assert_allclose(meta["prior_mass_by_bin"], meta["seen"] / meta["seen"].sum())
        # per-conformer prior = bin prior mass / retained quota in that bin
        q = np.asarray(meta["quotas"])
        expected = np.concatenate([np.full(int(q[k]), meta["prior_mass_by_bin"][k] / q[k]) for k in range(2)])
        np.testing.assert_allclose(bb.prior, expected)


if __name__ == "__main__":
    unittest.main()
