import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_workflow import (
    Assignment, Event, ReactionDAG, State, effective_L, state_rates,
    propagate, posterior_after_bridge, sample_uniform_backbone,
    sample_saw_chains, sample_freely_jointed_backbone, run_pipeline,
    stratified_backbone_prior,
)


class WorkflowTests(unittest.TestCase):
    def test_effective_L_fallback(self):
        J = np.array([[0.2, 0.4, 0.5]])
        q = np.array([[np.nan, 0.5, 0.0]])
        L = effective_L(J, q)
        np.testing.assert_allclose(L, [[0.2, 0.2, 0.0]])

    def test_posterior_and_ESS(self):
        prior = np.array([0.25, 0.25, 0.25, 0.25])
        L0 = np.array([0.0, 1.0, 1.0, 2.0])
        w, Z, ess = posterior_after_bridge(prior, L0)
        self.assertAlmostEqual(Z, 1.0)
        np.testing.assert_allclose(w.sum(), 1.0)
        self.assertAlmostEqual(ess, 1.0 / (w @ w))

    def test_two_step_dag(self):
        dag = ReactionDAG(("closed", "extended"), [
            State(0, (Event("first", 1),), (Assignment((), ((0,),)),)),
            State(1, (Event("close", 2), Event("extend", 3)),
                  (Assignment((0,), ((1,), (2,))),)),
            State(2, terminal_mass_fractions=(1.0, 0.0)),
            State(3, terminal_mass_fractions=(0.0, 1.0)),
        ])
        prior = np.array([0.5, 0.5])
        L = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        rates, ess, total = state_rates(dag.states[1], prior, L)
        np.testing.assert_allclose(rates, [0.5, 0.5])
        self.assertAlmostEqual(total, 1.0)
        out = propagate(dag, prior, L)
        self.assertAlmostEqual(out["mass_fractions"]["closed"], 0.5)
        self.assertAlmostEqual(out["mass_fractions"]["extended"], 0.5)
        self.assertAlmostEqual(sum(out["mass_fractions"].values()), 1.0)

    def test_sampler_shapes_and_hardcore(self):
        rng = np.random.default_rng(3)
        x = sample_freely_jointed_backbone(8, 9, rng, bond_length=0.5, hard_core=0.3)
        self.assertEqual(x.shape, (8, 9, 3))
        b = np.linalg.norm(np.diff(x, axis=1), axis=-1)
        np.testing.assert_allclose(b, 0.5)
        lib = sample_saw_chains(12, 5, rng, bond_length=0.35, turn_angle_deg=110, hard_core=0.28)
        self.assertEqual(lib.local.shape, (12, 5, 3))
        self.assertTrue(np.allclose(lib.local[:, 0], 0))
        for c in lib.local:
            for i in range(len(c)):
                for j in range(i + 2, len(c)):
                    self.assertGreaterEqual(np.linalg.norm(c[i] - c[j]), 0.28 - 1e-12)

    def test_stratified_prior_is_per_conformer(self):
        bb, meta = stratified_backbone_prior(
            [2, 2], [0.45], 8, np.array([0, 2, 4]), measurement_pair=(0, 2),
            rng=np.random.default_rng(1), batch_size=256,
            bond_length=0.4, hard_core=0.25,
        )
        self.assertEqual(len(bb.coords), 4)
        self.assertAlmostEqual(float(bb.prior.sum()), 1.0)
        self.assertEqual(meta["seen"].sum(), meta["raw_draws"])

    def test_tiny_end_to_end(self):
        rng = np.random.default_rng(11)
        bb = sample_uniform_backbone(10, 8, np.array([0, 2, 4, 7]), rng,
                                     bond_length=0.5, hard_core=0.28)
        lib = sample_saw_chains(16, 4, rng, bond_length=0.35, hard_core=0.25)
        dag = ReactionDAG(("closed", "extended"), [
            State(0, (Event("first", 1),), (Assignment((), ((0,),)),)),
            State(1, (Event("close", 2), Event("extend", 3)),
                  (Assignment((0,), ((1,), (2,))),)),
            State(2, terminal_mass_fractions=(1.0, 0.0)),
            State(3, terminal_mass_fractions=(0.0, 1.0)),
        ])
        out = run_pipeline(bb, lib, [(0, 2), (1, 3), (0, 1)], dag,
                           contact_radius=0.65, scaffold_radius=0.30,
                           n_contact_trials=8, n_clearance_trials=8, seed=1)
        self.assertEqual(out["J"].shape, (3, 10))
        self.assertEqual(out["L"].shape, (3, 10))
        self.assertTrue(np.isfinite(out["L"]).all())
        self.assertAlmostEqual(sum(out["mass_fractions"].values()) +
                               out["unknown_probability"] + out["stalled_probability"], 1.0)


if __name__ == "__main__":
    unittest.main()
