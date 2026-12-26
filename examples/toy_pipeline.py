#!/usr/bin/env python3
"""Tiny chemistry-free end-to-end workflow demonstration.

Backbone: freely-jointed chain with nonbonded hard-core.
Side chains: freely rotating SAW library anchored at backbone sites.
J: Monte-Carlo terminal-midpoint contact probability.
q: conditional scaffold clearance from the same definition (independent RNG).
DAG: start -> after-first-bridge -> {closed, extended}, with Bayesian branch weights.

This is a teaching/reference toy. Numerical values are NOT production results.
"""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_workflow import (
    Assignment, Event, ReactionDAG, State, sample_saw_chains,
    sample_uniform_backbone, run_pipeline,
)


def toy_dag():
    """Two-step abstract network: first bridge then close vs extend."""
    start = State(0, events=(Event("first_bridge", 1),),
                  assignments=(Assignment(formed=(), candidates=((0,),)),))
    after_first = State(1, events=(Event("close", 2), Event("extend", 3)),
                        assignments=(Assignment(formed=(0,), candidates=((1,), (2,))),))
    closed = State(2, terminal_mass_fractions=(1.0, 0.0))
    extended = State(3, terminal_mass_fractions=(0.0, 1.0))
    return ReactionDAG(("closed", "extended"), [start, after_first, closed, extended])


def main():
    rng = np.random.default_rng(20261226)
    anchors_at = np.array([0, 3, 6, 9], dtype=int)
    backbone = sample_uniform_backbone(
        n_conformers=140, n_beads=10, anchor_indices=anchors_at, rng=rng,
        bond_length=0.62, hard_core=0.30,
    )
    library = sample_saw_chains(
        n_chains=256, n_beads=5, rng=rng,
        bond_length=0.36, turn_angle_deg=110.0, hard_core=0.28,
    )
    # (first bridge, closing candidate, extension candidate)
    site_pairs = [(0, 2), (1, 3), (0, 1)]
    result = run_pipeline(
        backbone, library, site_pairs, toy_dag(), contact_radius=0.55,
        scaffold_radius=0.30, n_contact_trials=256, n_clearance_trials=320,
        seed=7101, first_pair_index=0, ess_cut=30.0,
    )
    print("backbone coords shape :", backbone.coords.shape)
    print("sidechain library     :", library.local.shape)
    print("site anchors at       :", anchors_at.tolist())
    print("J shape               :", result["J"].shape)
    print("J (P x N) row means   :", np.round(result["J"].mean(axis=1), 4).tolist())
    print("q finite fraction     :", round(result["q_finite_fraction"], 4))
    finite = result["q"][np.isfinite(result["q"])]
    print("q finite median/mean  :", (round(float(np.median(finite)), 4), round(float(finite.mean()), 4)) if finite.size else None)
    print("first-bridge Z        :", round(result["first_bridge_evidence"], 6))
    print("posterior ESS         :", round(result["first_bridge_posterior_ESS"], 2), "of", len(backbone.prior))
    raw_rates = result["rates_by_state"][1]
    print("event rates close/ext :", np.round(raw_rates, 4).tolist())
    print("branch prob close/ext :", np.round(raw_rates / raw_rates.sum(), 4).tolist())
    print("mass fractions        :", {k: round(100 * v, 3) for k, v in result["mass_fractions"].items()})
    print("unknown/stalled       :", round(result["unknown_probability"], 5), round(result["stalled_probability"], 5))
    out = Path(__file__).resolve().parent / "toy_results.npz"
    np.savez_compressed(out, J=result["J"], q=result["q"], L=result["L"],
                        n_contact=result["n_contact"], n_clear=result["n_clear"],
                        posterior=result["first_bridge_posterior"])
    print("saved", out.name)


if __name__ == "__main__":
    main()
