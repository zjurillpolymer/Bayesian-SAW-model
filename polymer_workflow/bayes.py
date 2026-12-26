"""Bayesian weights and state-level event rates.

Notation for a state s:
    Z_s       = sum_{assignments A in s} sum_i prior_i prod_{p in formed(A)} L_p(i)
    rate_e    = sum_A sum_i prior_i prod_{p in formed(A)} L_p(i) * sum_{c in candidates_e(A)} L_c(i) / Z_s
This is the full unreacted-carrier / arm-level DAG formula.  ``prior`` is the
backbone-conformer prior, L_p(i) is the effective pair kernel for site-pair p.
"""
from __future__ import annotations
import numpy as np


def effective_L(J: np.ndarray, q: np.ndarray) -> np.ndarray:
    """L = J*q where q is finite; if n_contact=0 (q=NaN) fallback qhat=1, so L=J."""
    J = np.asarray(J, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if J.shape != q.shape:
        raise ValueError("J and q must have the same shape (P,N)")
    return np.where(np.isfinite(q), J * q, J)


def posterior_after_bridge(prior: np.ndarray, L_first: np.ndarray):
    """Return (w, Z, ESS) for w_i = prior_i L_first_i / Z."""
    prior = np.asarray(prior, dtype=np.float64)
    z = float(prior @ L_first)
    if not np.isfinite(z) or z <= 0:
        raise ValueError("first-bridge evidence is non-positive or non-finite")
    w = prior * L_first / z
    ess = float((w.sum() ** 2) / (w @ w)) if np.any(w) else 0.0
    return w, z, ess


def state_rates(state, prior: np.ndarray, L: np.ndarray):
    """Compute event rates and ESS for one state (object with events/assignments).

    An assignment must have ``formed`` (site-pair indices) and ``candidates``
    (one iterable of site-pair indices per outgoing event).  Returns
    ``rates`` (len(events),), ``ess`` (float), ``evidence`` (float Z_s).
    """
    prior = np.asarray(prior, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)
    if L.shape[1] != len(prior):
        raise ValueError("L second dimension must equal number of conformers")
    n_events = len(state.events)
    n = L.shape[1]
    block = np.zeros(n, dtype=np.float64)
    acc = np.zeros((n_events, n), dtype=np.float64)
    for ass in state.assignments:
        w = prior.copy()
        for p in ass.formed:
            w = w * L[int(p)]
        block += w
        if len(ass.candidates) != n_events:
            raise ValueError("assignment candidates length must equal state event count")
        for ei, cand in enumerate(ass.candidates):
            if cand is None:
                continue
            for p in cand:
                acc[ei] += w * L[int(p)]
    total = float(block.sum())
    if total <= 0 or not np.isfinite(total):
        return np.zeros(n_events, dtype=np.float64), 0.0, total
    rates = acc.sum(axis=1) / total
    ess = float(total * total / (block @ block))
    return rates, ess, total
