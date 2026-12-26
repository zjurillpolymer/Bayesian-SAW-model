import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_workflow import (
    Assignment, Event, ReactionDAG, State, posterior_after_bridge,
    sample_uniform_backbone, sample_saw_chains, run_pipeline,
)


def toy_dag():
    return ReactionDAG(("closed", "extended"), [
        State(0, (Event("first", 1),), (Assignment((), ((0,),)),)),
        State(1, (Event("close", 2), Event("extend", 3)),
              (Assignment((0,), ((1,), (2,))),)),
        State(2, terminal_mass_fractions=(1.0, 0.0)),
        State(3, terminal_mass_fractions=(0.0, 1.0)),
    ])


class PipelineIntegrationTests(unittest.TestCase):
    @staticmethod
    def _inputs(seed=11):
        rng = np.random.default_rng(seed)
        bb = sample_uniform_backbone(10, 8, np.array([0, 2, 4, 7]), rng,
                                     bond_length=0.5, hard_core=0.28)
        lib = sample_saw_chains(16, 4, rng, bond_length=0.35, hard_core=0.25)
        return bb, lib

    def _run(self, bb, lib, seed=1):
        return run_pipeline(bb, lib, [(0, 2), (1, 3), (0, 1)], toy_dag(),
                            contact_radius=0.65, scaffold_radius=0.30,
                            n_contact_trials=8, n_clearance_trials=8, seed=seed)

    def test_tiny_end_to_end_shapes_bounds_and_conservation(self):
        bb, lib = self._inputs()
        out = self._run(bb, lib)
        self.assertEqual(out["J"].shape, (3, 10))
        self.assertEqual(out["L"].shape, (3, 10))
        self.assertTrue(np.all((out["J"] >= 0) & (out["J"] <= 1)))
        self.assertTrue(np.isfinite(out["L"]).all())
        self.assertTrue(np.all(out["n_clear"] <= out["n_contact"]))
        self.assertTrue(np.all(out["n_contact"] <= 8))
        self.assertAlmostEqual(sum(out["mass_fractions"].values()) +
                               out["unknown_probability"] + out["stalled_probability"], 1.0)

    def test_pipeline_is_reproducible_with_same_seed(self):
        bb, lib = self._inputs()
        a = self._run(bb, lib, seed=7)
        b = self._run(bb, lib, seed=7)
        c = self._run(bb, lib, seed=8)
        for k in ("J", "q", "L", "n_contact", "n_clear", "first_bridge_posterior"):
            if k == "q":
                np.testing.assert_array_equal(np.isnan(a[k]), np.isnan(b[k]))
                np.testing.assert_allclose(a[k], b[k], equal_nan=True)
            else:
                np.testing.assert_array_equal(a[k], b[k])
        self.assertFalse(np.array_equal(a["J"], c["J"]))
        self.assertEqual(a["mass_fractions"], b["mass_fractions"])

    def test_first_bridge_posterior_returned_matches_definition(self):
        bb, lib = self._inputs()
        out = self._run(bb, lib, seed=4)
        w, Z, ess = posterior_after_bridge(bb.prior, out["L"][0])
        np.testing.assert_allclose(out["first_bridge_posterior"], w)
        self.assertAlmostEqual(out["first_bridge_evidence"], Z)
        self.assertAlmostEqual(out["first_bridge_posterior_ESS"], ess)
        self.assertAlmostEqual(float(w.sum()), 1.0)

    def test_branch_probabilities_used_by_pipeline_match_state_rates(self):
        bb, lib = self._inputs()
        out = self._run(bb, lib, seed=5)
        rates = out["rates_by_state"][1]
        p = rates / rates.sum()
        self.assertAlmostEqual(out["mass_fractions"]["closed"], float(p[0]))
        self.assertAlmostEqual(out["mass_fractions"]["extended"], float(p[1]))


if __name__ == "__main__":
    unittest.main()
