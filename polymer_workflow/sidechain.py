"""Generic side-chain sampling: fixed-geometry freely rotating SAW chains.

The local library is anchored at bead 0 = origin.  Every later bead is at a
fixed bond length and fixed turning angle; the torsion angle is uniform and a
simple excluded-volume test removes intra-chain clashes.  This is the
chemistry-free analogue of the production free-chain library.  Terminal
contact uses the midpoint of the last two beads (a C=C-like midpoint).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SidechainLibrary:
    local: np.ndarray  # (M, L, 3), anchored local coordinates in nm; bead0=(0,0,0)

    def __post_init__(self):
        x = np.asarray(self.local, dtype=np.float64)
        object.__setattr__(self, "local", x)
        if x.ndim != 3 or x.shape[2] != 3 or x.shape[0] == 0 or x.shape[1] < 2:
            raise ValueError("local must have shape (M, L>=2, 3)")
        if not np.isfinite(x).all():
            raise ValueError("non-finite side-chain coordinates")
        if np.max(np.abs(x[:, 0])) > 1e-12:
            raise ValueError("bead 0 of every local chain must be the origin anchor")

    @property
    def n_chains(self):
        return self.local.shape[0]

    @property
    def n_beads(self):
        return self.local.shape[1]

    def terminal_midpoints(self):
        """Midpoint of the last two beads, local frame, shape (M,3)."""
        return 0.5 * (self.local[:, -1] + self.local[:, -2])


def sample_saw_chains(
    n_chains: int,
    n_beads: int,
    rng: np.random.Generator,
    bond_length: float = 0.35,
    turn_angle_deg: float = 110.0,
    hard_core: float = 0.30,
    max_attempts: int | None = None,
) -> SidechainLibrary:
    """Sample independent freely rotating chains with excluded volume.

    ``turn_angle_deg`` is the angle between successive bond vectors.  A chain is
    rejected if any non-adjacent bead pair (index gap >= 2) is closer than
    ``hard_core``.  The first bead is fixed at the origin.
    """
    if n_chains <= 0 or n_beads < 2:
        raise ValueError("need n_chains>0 and n_beads>=2")
    if max_attempts is None:
        max_attempts = max(10000, 2000 * n_chains)
    ct = np.cos(np.deg2rad(turn_angle_deg))
    st = np.sin(np.deg2rad(turn_angle_deg))
    out = np.empty((n_chains, n_beads, 3), dtype=np.float64)
    found = 0
    attempts = 0
    while found < n_chains:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("side-chain SAW acceptance too low; relax hard_core/turn angle")
        x = np.zeros((n_beads, 3), dtype=np.float64)
        prev = np.array([0.0, 0.0, 1.0])
        ok = True
        for i in range(1, n_beads):
            # orthonormal basis perpendicular to the previous directed bond
            aux = np.array([1.0, 0.0, 0.0]) if abs(prev[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u = np.cross(prev, aux)
            u /= np.linalg.norm(u)
            w = np.cross(prev, u)
            phi = rng.uniform(0.0, 2.0 * np.pi)
            direction = ct * prev + st * (np.cos(phi) * u + np.sin(phi) * w)
            new = x[i - 1] + bond_length * direction
            for j in range(0, i - 1):
                if np.sum((new - x[j]) ** 2) < hard_core * hard_core:
                    ok = False
                    break
            if not ok:
                break
            x[i] = new
            prev = direction
        if ok:
            out[found] = x
            found += 1
    return SidechainLibrary(out)


def random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-uniform random 3x3 rotation matrices (unit quaternion method)."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def placed_sidechains(library: SidechainLibrary, anchors: np.ndarray, rng: np.random.Generator):
    """For each anchor draw one random library member and a random SO(3) rotation.

    anchors: (...,3).  Returns (..., L, 3).  For production one would normally
    replace the random rotation by a graft-frame orientation distribution; the
    contact/repulsion code only consumes placed coordinates.
    """
    a = np.asarray(anchors, dtype=np.float64)
    shape = a.shape[:-1]
    n = int(np.prod(shape))
    pick = rng.integers(0, library.n_chains, size=n)
    R = random_rotations(n, rng)
    local = library.local[pick]
    out = np.einsum("nij,nlj->nli", R, local) + a.reshape(n, 1, 3)
    return out.reshape(*shape, library.n_beads, 3)
