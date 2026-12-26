import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_workflow import (
    BackboneEnsemble, SidechainLibrary, effective_L, estimate_contact_matrix,
    estimate_clearance_q, sequential_clearance_mask,
)


class ContactRepulsionTests(unittest.TestCase):
    def test_contact_matrix_bounds_and_seed_reproducibility(self):
        rng = np.random.default_rng(21)
        bb = BackboneEnsemble(np.random.default_rng(20).normal(size=(7, 8, 3)),
                              np.array([0, 2, 4, 6]), np.full(7, 1 / 7))
        arr = np.random.default_rng(22).normal(size=(12, 4, 3)) * 0.1
        arr[:, 0] = 0.0
        lib = SidechainLibrary(arr)
        pairs = [(0, 2), (1, 3), (0, 1)]
        J1 = estimate_contact_matrix(bb, lib, pairs, 1.0, 32, np.random.default_rng(3))
        J2 = estimate_contact_matrix(bb, lib, pairs, 1.0, 32, np.random.default_rng(3))
        self.assertEqual(J1.shape, (3, 7))
        self.assertTrue(np.all((J1 >= 0) & (J1 <= 1)))
        np.testing.assert_array_equal(J1, J2)

    def test_trivial_contact_probability_is_one_or_zero(self):
        zero_lib = SidechainLibrary(np.zeros((2, 2, 3), dtype=float))
        same = BackboneEnsemble(np.zeros((3, 2, 3)), np.array([0, 1]), np.full(3, 1 / 3))
        J = estimate_contact_matrix(same, zero_lib, [(0, 1)], 0.45, 10, np.random.default_rng(1))
        np.testing.assert_array_equal(J, np.ones((1, 3)))
        coords = np.zeros((3, 2, 3)); coords[:, 1, 0] = 2.0
        far = BackboneEnsemble(coords, np.array([0, 1]), np.full(3, 1 / 3))
        J = estimate_contact_matrix(far, zero_lib, [(0, 1)], 0.45, 10, np.random.default_rng(1))
        np.testing.assert_array_equal(J, np.zeros((1, 3)))

    def test_zero_contact_q_is_nan_and_L_falls_back_to_J(self):
        zero_lib = SidechainLibrary(np.zeros((2, 2, 3), dtype=float))
        coords = np.zeros((3, 2, 3)); coords[:, 1, 0] = 2.0
        far = BackboneEnsemble(coords, np.array([0, 1]), np.full(3, 1 / 3))
        out = estimate_clearance_q(far, zero_lib, [(0, 1)], 0.45, 0.30, 7, np.random.default_rng(1))
        self.assertTrue(np.isnan(out["q"]).all())
        self.assertTrue((out["n_contact"] == 0).all())
        J = np.array([[0.2, 0.4, 0.5]])
        np.testing.assert_array_equal(effective_L(J, out["q"]), J)

    def test_contact_but_all_blocked_has_q_zero_not_nan(self):
        zero_lib = SidechainLibrary(np.zeros((2, 2, 3), dtype=float))
        same = BackboneEnsemble(np.zeros((3, 2, 3)), np.array([0, 1]), np.full(3, 1 / 3))
        # Every non-anchor side-chain bead is at the scaffold atom, and all checks are enabled.
        mask = np.ones((1, 2 * (2 - 1), 2), dtype=bool)
        out = estimate_clearance_q(same, zero_lib, [(0, 1)], 0.45, 0.30, 5, np.random.default_rng(1), mask)
        self.assertTrue((out["n_contact"] == 5).all())
        self.assertTrue((out["n_clear"] == 0).all())
        self.assertTrue((out["q"] == 0).all())
        J = np.ones((1, 3))
        np.testing.assert_array_equal(effective_L(J, out["q"]), np.zeros_like(J))

    def test_sequential_clearance_mask_topology_exemption(self):
        coords = np.zeros((1, 6, 3))
        bb = BackboneEnsemble(coords, np.array([0, 3]), np.ones(1))
        mask = sequential_clearance_mask(bb, n_side_beads=4, site_pairs=[(0, 1)], bead_exclusion=4)
        self.assertEqual(mask.shape, (1, 6, 6))
        for side, anchor in enumerate((0, 3)):
            for k in range(1, 4):
                row = side * 3 + (k - 1)
                expect = np.abs(np.arange(6) - anchor) + k >= 4
                np.testing.assert_array_equal(mask[0, row], expect)

    def test_clearance_counts_bounds_and_q_ratio(self):
        rng = np.random.default_rng(25)
        bb = BackboneEnsemble(np.random.default_rng(26).normal(size=(5, 8, 3)),
                              np.array([0, 2, 4, 6]), np.full(5, 1 / 5))
        arr = np.random.default_rng(27).normal(size=(10, 4, 3)) * 0.2
        arr[:, 0] = 0.0
        lib = SidechainLibrary(arr)
        out = estimate_clearance_q(bb, lib, [(0, 2), (0, 1)], 1.2, 0.30, 17, rng)
        nc, ncl, q = out["n_contact"], out["n_clear"], out["q"]
        self.assertTrue(np.all(nc >= 0) and np.all(nc <= 17))
        self.assertTrue(np.all(ncl >= 0) and np.all(ncl <= nc))
        np.testing.assert_array_equal(np.isnan(q), nc == 0)
        finite = nc > 0
        np.testing.assert_allclose(q[finite], ncl[finite] / nc[finite])
        self.assertTrue(np.all((q[finite] >= 0) & (q[finite] <= 1)))


if __name__ == "__main__":
    unittest.main()
