import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_workflow import SidechainLibrary, sample_saw_chains, random_rotations, placed_sidechains


class SidechainTests(unittest.TestCase):
    def test_saw_geometry_fixed_bonds_and_hard_core(self):
        rng = np.random.default_rng(7)
        lib = sample_saw_chains(15, 5, rng, bond_length=0.35, turn_angle_deg=110.0, hard_core=0.28)
        self.assertEqual(lib.local.shape, (15, 5, 3))
        self.assertEqual(lib.n_chains, 15)
        self.assertEqual(lib.n_beads, 5)
        np.testing.assert_allclose(lib.local[:, 0], 0.0)
        np.testing.assert_allclose(np.linalg.norm(np.diff(lib.local, axis=1), axis=-1), 0.35)
        for c in lib.local:
            for i in range(len(c)):
                for j in range(i + 2, len(c)):
                    self.assertGreaterEqual(np.linalg.norm(c[i] - c[j]), 0.28 - 1e-12)

    def test_saw_sampler_reproducible(self):
        a = sample_saw_chains(6, 5, np.random.default_rng(19), bond_length=0.3, hard_core=0.25)
        b = sample_saw_chains(6, 5, np.random.default_rng(19), bond_length=0.3, hard_core=0.25)
        c = sample_saw_chains(6, 5, np.random.default_rng(20), bond_length=0.3, hard_core=0.25)
        np.testing.assert_array_equal(a.local, b.local)
        self.assertFalse(np.array_equal(a.local, c.local))

    def test_terminal_midpoint_definition(self):
        lib = SidechainLibrary(np.array([[[0, 0, 0], [1, 0, 0], [1, 0, 2]]], dtype=float))
        np.testing.assert_allclose(lib.terminal_midpoints(), [[1.0, 0.0, 1.0]])

    def test_rotations_are_proper_orthogonal(self):
        R = random_rotations(50, np.random.default_rng(4))
        ids = np.einsum("nij,nkj->nik", R, R)
        np.testing.assert_allclose(ids, np.broadcast_to(np.eye(3), (50, 3, 3)), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)

    def test_placement_pins_anchor_bead_to_site(self):
        lib = sample_saw_chains(8, 4, np.random.default_rng(2), bond_length=0.3, hard_core=0.25)
        anchors = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        pos = placed_sidechains(lib, anchors, np.random.default_rng(9))
        self.assertEqual(pos.shape, (2, 4, 3))
        np.testing.assert_allclose(pos[:, 0], anchors)


if __name__ == "__main__":
    unittest.main()
