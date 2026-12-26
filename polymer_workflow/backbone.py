"""Generic backbone sampling.

The production project samples backbone *proposal* conformers from local
torsional proposals and accepts them with a hard-core (graph-distance >= 4)
rule.  This module keeps the generic part (proposal + hard-core + optional
distance-stratified prior) while leaving chemistry out of the core package.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class BackboneEnsemble:
    """Backbone conformers and their prior weights.

    coords        : (N, B, 3) backbone-site (or scaffold) coordinates, nm.
    anchor_indices: (S,) indices into the B coordinates used as graft anchors.
    prior         : (N,) probability weights, normalized to 1.
    """
    coords: np.ndarray
    anchor_indices: np.ndarray
    prior: np.ndarray

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=np.float64)
        self.anchor_indices = np.asarray(self.anchor_indices, dtype=int)
        self.prior = np.asarray(self.prior, dtype=np.float64)
        if self.coords.ndim != 3 or self.coords.shape[2] != 3:
            raise ValueError("coords must have shape (N, B, 3)")
        if self.prior.shape != (len(self.coords),):
            raise ValueError("prior must have length N")
        if not np.isfinite(self.prior).all() or np.any(self.prior < 0):
            raise ValueError("prior must be finite and non-negative")
        if self.prior.sum() <= 0:
            raise ValueError("prior must have positive mass")
        if self.anchor_indices.ndim != 1:
            raise ValueError("anchor_indices must be 1-D")
        if np.any(self.anchor_indices < 0) or np.any(self.anchor_indices >= self.coords.shape[1]):
            raise ValueError("anchor index out of range")

    @property
    def anchors(self) -> np.ndarray:
        """Return (N, S, 3) graft-anchor coordinates."""
        return self.coords[:, self.anchor_indices, :]

    @property
    def n_conformers(self) -> int:
        return len(self.coords)

    @property
    def n_sites(self) -> int:
        return len(self.anchor_indices)


def _random_directions(n: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    bad = norm[:, 0] == 0
    while np.any(bad):
        v[bad] = rng.normal(size=(int(bad.sum()), 3))
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        bad = norm[:, 0] == 0
    return v / norm


def sample_freely_jointed_backbone(
    n_conformers: int,
    n_beads: int,
    rng: np.random.Generator,
    bond_length: float = 0.45,
    hard_core: float = 0.32,
    max_attempts: Optional[int] = None,
) -> np.ndarray:
    """Draw generic freely-jointed backbone bead chains with nonbonded exclusion.

    This is a chemistry-free stand-in for the production local-torsion proposal
    + hard-core rejection step.  Nonbonded pairs are bead pairs with index gap
    >= 2.  Returns coordinates (n_conformers, n_beads, 3), first bead at origin.
    """
    if n_conformers < 0 or n_beads < 1:
        raise ValueError("n_conformers must be non-negative and n_beads >= 1")
    if max_attempts is None:
        max_attempts = max(1000, 500 * n_conformers)
    if n_beads == 1:
        return np.zeros((n_conformers, 1, 3), dtype=np.float64)
    out = np.empty((n_conformers, n_beads, 3), dtype=np.float64)
    found = 0
    attempts = 0
    while found < n_conformers:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("backbone proposal acceptance too low; relax hard_core or quotas")
        x = np.zeros((n_beads, 3), dtype=np.float64)
        x[1:] = bond_length * _random_directions(n_beads - 1, rng)
        x = np.cumsum(x, axis=0)
        ok = True
        for i in range(n_beads):
            for j in range(i + 2, n_beads):
                if np.sum((x[i] - x[j]) ** 2) < hard_core * hard_core:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out[found] = x
            found += 1
    return out


def sample_uniform_backbone(
    n_conformers: int,
    n_beads: int,
    anchor_indices: np.ndarray,
    rng: np.random.Generator,
    **kwargs,
) -> BackboneEnsemble:
    """Convenience wrapper: freely-jointed proposals accepted by hard-core, uniform prior."""
    coords = sample_freely_jointed_backbone(n_conformers, n_beads, rng, **kwargs)
    prior = np.full(n_conformers, 1.0 / n_conformers, dtype=np.float64)
    return BackboneEnsemble(coords, np.asarray(anchor_indices, dtype=int), prior)


def stratified_backbone_prior(
    quotas,
    edges,
    n_beads: int,
    anchor_indices: np.ndarray,
    measurement_pair=(0, 2),
    rng: Optional[np.random.Generator] = None,
    batch_size: int = 512,
    **proposal_kwargs,
):
    """Draw a distance-stratified backbone library and retain the proposal prior.

    Parameters
    ----------
    quotas : sequence[int]
        Number of conformers to keep in each distance bin.
    edges : sequence[float]
        Interior bin edges; len(edges)=n_bins-1.  The distance is measured
        between anchors ``measurement_pair``.
    proposal_kwargs :
        Passed to :func:`sample_freely_jointed_backbone` (bond_length etc).

    The prior is the empirical proposal mass of each bin (total raw proposals
    seen in that bin divided by all raw proposals), exactly as in stratified
    sampling: equal retained quotas do *not* imply equal prior probabilities.
    """
    rng = rng or np.random.default_rng(0)
    quotas = np.asarray(quotas, dtype=int)
    edges = np.asarray(edges, dtype=float)
    n_bins = len(quotas)
    if len(edges) != n_bins - 1:
        raise ValueError("len(edges) must equal len(quotas)-1")
    ia, ib = int(measurement_pair[0]), int(measurement_pair[1])
    if not (0 <= ia < len(anchor_indices) and 0 <= ib < len(anchor_indices)):
        raise ValueError("measurement_pair out of range")
    kept = [[] for _ in range(n_bins)]
    seen = np.zeros(n_bins, dtype=np.int64)
    held = np.zeros(n_bins, dtype=np.int64)
    draws = 0
    while np.any(held < quotas):
        x = sample_freely_jointed_backbone(batch_size, n_beads, rng, **proposal_kwargs)
        # Bin the measurement-anchor distance from the proposed raw coordinates.
        d = np.linalg.norm(x[:, anchor_indices[ib]] - x[:, anchor_indices[ia]], axis=1)
        b = np.searchsorted(edges, d, side="right")
        for k in range(n_bins):
            idx = np.flatnonzero(b == k)
            seen[k] += len(idx)
            room = quotas[k] - held[k]
            if room > 0 and len(idx):
                take = idx[:room]
                kept[k].append(x[take])
                held[k] += len(take)
        draws += batch_size
    coords = np.concatenate([np.concatenate(k) for k in kept], axis=0)
    prior_mass = seen / seen.sum()
    # The ensemble stores a per-conformer prior, so divide each bin mass
    # equally among the quota of retained conformers in that bin.
    per_conformer = np.concatenate([np.full(int(quotas[k]), prior_mass[k] / quotas[k])
                                    for k in range(n_bins)])
    prior = per_conformer / per_conformer.sum()
    return BackboneEnsemble(coords, np.asarray(anchor_indices, dtype=int), prior), {
        "seen": seen,
        "quotas": quotas,
        "prior_mass_by_bin": prior_mass,
        "raw_draws": int(draws),
        "edges": edges,
    }
