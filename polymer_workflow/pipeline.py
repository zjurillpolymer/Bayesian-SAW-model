"""End-to-end generic workflow: backbone -> side chains -> J, q -> L -> Bayesian DAG."""
from __future__ import annotations
import numpy as np
from .contact import estimate_contact_matrix
from .repulsion import estimate_clearance_q
from .bayes import effective_L, posterior_after_bridge
from .dag import propagate


def run_pipeline(
    backbone,
    library,
    site_pairs,
    dag,
    contact_radius: float,
    scaffold_radius: float,
    n_contact_trials: int,
    n_clearance_trials: int,
    seed: int,
    first_pair_index: int = 0,
    clearance_mask: np.ndarray | None = None,
    ess_cut: float | None = None,
) -> dict:
    """Run the full abstract workflow with reproducible independent RNG streams.

    Returns J, q, n_contact/n_clear q counts, L=J*q(fallback1), first-bridge
    posterior/evidence, and DAG propagation. Arrays use internal convention
    J,q,L shape (P,N) and prior shape (N,).
    """
    ss = np.random.SeedSequence(int(seed))
    rng_contact, rng_repulsion = [np.random.default_rng(s) for s in ss.spawn(2)]
    J = estimate_contact_matrix(
        backbone, library, site_pairs, contact_radius, n_contact_trials, rng_contact
    )
    rep = estimate_clearance_q(
        backbone, library, site_pairs, contact_radius, scaffold_radius,
        n_clearance_trials, rng_repulsion, clearance_mask=clearance_mask,
    )
    q = rep["q"]
    L = effective_L(J, q)
    if first_pair_index < 0 or first_pair_index >= len(site_pairs):
        raise ValueError("first_pair_index out of range")
    w, evidence, post_ess = posterior_after_bridge(backbone.prior, L[first_pair_index])
    out = propagate(dag, backbone.prior, L, ess_cut=ess_cut)
    return {
        "J": J,
        "q": q,
        "L": L,
        "n_contact": rep["n_contact"],
        "n_clear": rep["n_clear"],
        "first_bridge_posterior": w,
        "first_bridge_evidence": evidence,
        "first_bridge_posterior_ESS": post_ess,
        "q_finite_fraction": float(np.isfinite(q).mean()),
        **out,
    }
