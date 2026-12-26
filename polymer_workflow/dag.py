"""Small, chemistry-free reaction-DAG representation and propagation.

A state has optional outgoing events.  If terminal_mass_fractions is given the
state is terminal and contributes its current probability times that vector to
the product categories.  For non-terminal states transitional probabilities
are the state-level rates from :mod:`polymer_workflow.bayes`, normalized over
the outgoing events.  States must be topologically ordered by id (child id >
parent id), as in the production graph JSON.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np
from .bayes import state_rates


@dataclass(frozen=True)
class Event:
    name: str
    child: int


@dataclass(frozen=True)
class Assignment:
    formed: tuple[int, ...]
    # one candidate site-pair tuple per outgoing event
    candidates: tuple[tuple[int, ...], ...]


@dataclass
class State:
    id: int
    events: tuple[Event, ...] = ()
    assignments: tuple[Assignment, ...] = ()
    terminal_mass_fractions: Optional[tuple[float, ...]] = None


@dataclass
class ReactionDAG:
    categories: tuple[str, ...]
    states: list[State]

    def __post_init__(self):
        if not self.states:
            raise ValueError("empty DAG")
        ids = [s.id for s in self.states]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate state ids")
        if sorted(ids) != list(range(len(ids))):
            raise ValueError("state ids must be contiguous 0..S-1 (topological order)")
        for s in self.states:
            if s.terminal_mass_fractions is not None and len(s.terminal_mass_fractions) != len(self.categories):
                raise ValueError("terminal vector length != number of categories")
            for ev in s.events:
                if ev.child not in ids:
                    raise ValueError("event child id missing")
                if ev.child <= s.id:
                    raise ValueError("states must be ordered with child id > parent id")


def propagate(
    dag: ReactionDAG,
    prior: np.ndarray,
    L: np.ndarray,
    ess_cut: Optional[float] = None,
) -> dict:
    """Propagate the arm-level DAG; return mass fractions, ESS and diagnostics.

    ``ess_cut`` mirrors the production quality gate: a state with more than one
    competing event and ESS below the cut is counted as unknown instead of
    contributing a noisy branch ratio. Terminal states never need the gate.
    """
    prior = np.asarray(prior, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)
    states = sorted(dag.states, key=lambda s: s.id)
    n = len(prior)
    flow = np.zeros(len(states), dtype=np.float64)
    flow[0] = 1.0
    masses = np.zeros(len(dag.categories), dtype=np.float64)
    unknown = 0.0
    stalled = 0.0
    rates_by_state, ess_by_state = {}, {}
    records = []
    for st in states:
        p = float(flow[st.id])
        if st.terminal_mass_fractions is not None:
            masses += p * np.asarray(st.terminal_mass_fractions, dtype=np.float64)
            continue
        if not st.events:
            stalled += p
            continue
        rates, ess, total = state_rates(st, prior, L)
        rates_by_state[st.id] = rates
        ess_by_state[st.id] = ess
        if ess_cut is not None and len(st.events) > 1 and ess < ess_cut:
            unknown += p
            records.append({"state": st.id, "probability": p, "ESS": ess, "reason": "below ESS cut"})
            continue
        denom = float(rates.sum())
        if not np.isfinite(denom) or denom <= 0:
            if ess_cut is None:
                stalled += p
            else:
                unknown += p
                records.append({"state": st.id, "probability": p, "ESS": ess, "reason": "zero total rate"})
            continue
        records.append({"state": st.id, "probability": p, "ESS": ess})
        for ev, q in zip(st.events, rates / denom):
            flow[ev.child] += p * q
    total = float(masses.sum() + unknown + stalled)
    if abs(total - 1.0) > 1e-8:
        raise RuntimeError("probability not conserved in DAG propagation")
    return {
        "mass_fractions": dict(zip(dag.categories, masses.tolist())),
        "unknown_probability": float(unknown),
        "stalled_probability": float(stalled),
        "state_probability": flow,
        "ess_by_state": ess_by_state,
        "rates_by_state": rates_by_state,
        "reached_records": records,
    }
