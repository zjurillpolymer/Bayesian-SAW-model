import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_workflow import (
    Assignment, Event, ReactionDAG, State, effective_L, state_rates,
    propagate, posterior_after_bridge,
)


def two_step_dag():
    return ReactionDAG(("closed", "extended"), [
        State(0, (Event("first", 1),), (Assignment((), ((0,),)),)),
        State(1, (Event("close", 2), Event("extend", 3)),
              (Assignment((0,), ((1,), (2,))),)),
        State(2, terminal_mass_fractions=(1.0, 0.0)),
        State(3, terminal_mass_fractions=(0.0, 1.0)),
    ])


class BayesDagTests(unittest.TestCase):
    def test_effective_L_fallback_and_zero(self):
        J = np.array([[0.2, 0.4, 0.5], [0.1, 0.3, 0.2]])
        q = np.array([[np.nan, 0.5, 0.0], [1.0, np.nan, 0.0]])
        L = effective_L(J, q)
        np.testing.assert_allclose(L, [[0.2, 0.2, 0.0], [0.1, 0.3, 0.0]])
        with self.assertRaises(ValueError):
            effective_L(J, q[:, :2])

    def test_posterior_evidence_normalization_and_ESS(self):
        prior = np.array([0.25, 0.25, 0.25, 0.25])
        L0 = np.array([0.0, 1.0, 1.0, 2.0])
        w, Z, ess = posterior_after_bridge(prior, L0)
        self.assertAlmostEqual(Z, 1.0)
        np.testing.assert_allclose(w, [0.0, 0.25, 0.25, 0.5])
        self.assertAlmostEqual(ess, 1.0 / (w @ w))
        with self.assertRaises(ValueError):
            posterior_after_bridge(prior, np.zeros(4))

    def test_state_rates_with_multiple_assignments_matches_explicit_sum(self):
        prior = np.array([0.2, 0.3, 0.5])
        L = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.2], [0.5, 0.5, 0.5], [0.2, 0.8, 0.1]])
        state = State(1, (Event("e1", 2), Event("e2", 3)),
                      (Assignment(formed=(0,), candidates=((1,), (2,))),
                       Assignment(formed=(3,), candidates=((0, 1), (3,)))))
        rates, ess, Z = state_rates(state, prior, L)
        w1 = prior * L[0]; w2 = prior * L[3]
        block = w1 + w2
        acc1 = w1 * L[1] + w2 * (L[0] + L[1])
        acc2 = w1 * L[2] + w2 * L[3]
        Z_expect = float(block.sum())
        self.assertAlmostEqual(Z, Z_expect)
        np.testing.assert_allclose(rates, [acc1.sum() / Z_expect, acc2.sum() / Z_expect])
        self.assertAlmostEqual(ess, Z_expect ** 2 / (block @ block))

    def test_two_step_dag_exact_mass_and_branch_probability(self):
        dag = two_step_dag()
        prior = np.array([0.2, 0.3, 0.5])
        L = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.2], [0.5, 0.5, 0.5]])
        out = propagate(dag, prior, L)
        w, Z, _ = posterior_after_bridge(prior, L[0])
        closed = float((w @ L[1]) / (w @ L[1] + w @ L[2]))
        self.assertAlmostEqual(out["mass_fractions"]["closed"], closed)
        self.assertAlmostEqual(out["mass_fractions"]["extended"], 1.0 - closed)
        self.assertAlmostEqual(sum(out["mass_fractions"].values()), 1.0)
        self.assertEqual(out["unknown_probability"], 0.0)
        self.assertEqual(out["stalled_probability"], 0.0)

    def test_ess_gate_moves_probability_to_unknown_with_mass_conservation(self):
        dag = two_step_dag()
        prior = np.array([0.5, 0.5])
        L = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        out = propagate(dag, prior, L, ess_cut=1e6)
        self.assertAlmostEqual(out["unknown_probability"], 1.0)
        self.assertAlmostEqual(sum(out["mass_fractions"].values()), 0.0)
        self.assertAlmostEqual(out["stalled_probability"], 0.0)

    def test_zero_total_after_first_bridge_is_stalled(self):
        dag = ReactionDAG(("dead", "other"), [
            State(0, (Event("first", 1),), (Assignment((), ((0,),)),)),
            State(1, (Event("dead", 2), Event("other", 3)),
                  (Assignment((0,), ((), ())),)),
            State(2, terminal_mass_fractions=(1.0, 0.0)),
            State(3, terminal_mass_fractions=(0.0, 1.0)),
        ])
        prior = np.array([0.5, 0.5])
        L = np.array([[1.0, 2.0], [0.1, 0.2]])
        out = propagate(dag, prior, L)
        self.assertAlmostEqual(out["stalled_probability"], 1.0)
        self.assertAlmostEqual(sum(out["mass_fractions"].values()), 0.0)

    def test_invalid_dag_structure_is_rejected(self):
        with self.assertRaises(ValueError):  # child must be after parent
            ReactionDAG(("x",), [State(1, (Event("bad", 0),)), State(0)])
        with self.assertRaises(ValueError):  # duplicate ids
            ReactionDAG(("x",), [State(0), State(0)])
        with self.assertRaises(ValueError):  # terminal vector length
            ReactionDAG(("x", "y"), [State(0, terminal_mass_fractions=(1.0,))])
        with self.assertRaises(ValueError):  # missing child
            ReactionDAG(("x",), [State(0, (Event("bad", 2),), (Assignment((), ((0,),)),))])
        bad = ReactionDAG(("x",), [State(0, (Event("a", 1),), (Assignment((), ((), ())),)),
                                   State(1, terminal_mass_fractions=(1.0,))])
        with self.assertRaises(ValueError):  # assignment candidates count != events
            propagate(bad, np.array([0.5, 0.5]), np.array([[1.0, 1.0]]))


if __name__ == "__main__":
    unittest.main()
