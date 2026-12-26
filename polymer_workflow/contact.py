"""Monte-Carlo contact matrix J: terminal midpoint distance <= contact radius."""
from __future__ import annotations
import numpy as np
from .sidechain import SidechainLibrary, random_rotations


def _random_midpoints(library: SidechainLibrary, anchors: np.ndarray, n_trials: int, rng):
    """Draw n_trials random rotated terminal midpoints per anchor: (N,T,3)."""
    n = len(anchors)
    mid = library.terminal_midpoints()  # (M,3), local frame
    pick = rng.integers(0, library.n_chains, size=(n, n_trials))
    rot = random_rotations(n * n_trials, rng).reshape(n, n_trials, 3, 3)
    return np.einsum("ntij,ntj->nti", rot, mid[pick]) + anchors[:, None, :]


def estimate_contact_matrix(
    backbone,
    library: SidechainLibrary,
    site_pairs,
    contact_radius: float,
    n_trials: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Estimate J[p,n] = P(||midpoint_i - midpoint_j|| <= contact_radius).

    Uses direct side-chain-pair draws in the style of the table-generation
    Monte Carlo.  For production large runs one would replace this by a
    precomputed orientation-averaged interpolator with the same interface.
    """
    site_pairs = [tuple(map(int, p)) for p in site_pairs]
    anchors = backbone.anchors
    n = len(anchors)
    J = np.empty((len(site_pairs), n), dtype=np.float64)
    for p, (i, j) in enumerate(site_pairs):
        mi = _random_midpoints(library, anchors[:, i], n_trials, rng)
        mj = _random_midpoints(library, anchors[:, j], n_trials, rng)
        d2 = np.sum((mi - mj) ** 2, axis=-1)
        J[p] = (d2 <= contact_radius * contact_radius).mean(axis=1)
    return J
