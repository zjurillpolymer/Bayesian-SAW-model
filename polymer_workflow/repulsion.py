"""Scaffold exclusion conditional on terminal contact: q = n_clear / n_contact."""
from __future__ import annotations
import numpy as np
from .sidechain import SidechainLibrary, random_rotations


def sequential_clearance_mask(
    backbone,
    n_side_beads: int,
    site_pairs,
    bead_exclusion: int = 4,
) -> np.ndarray:
    """Build a generic topology-exemption mask for a sequential bead backbone.

    Mask shape (P, 2*(L-1), B): side-chain beads 1..L-1 from both sites in
    order [left beads, right beads].  A side-chain bead at graph step k from
    its anchor is exempt from checking backbone atom j when
    dist_backbone(anchor,j) + k < bead_exclusion.  For a simple sequential
    backbone dist=|j-anchor_index|.  For a branched backbone pass an explicit
    mask to estimate_q instead.
    """
    site_pairs = [tuple(map(int, p)) for p in site_pairs]
    coords = backbone.coords
    n = len(coords)
    b = coords.shape[1]
    anchor_idx = backbone.anchor_indices
    p_count = len(site_pairs)
    mask = np.zeros((p_count, 2 * (n_side_beads - 1), b), dtype=bool)
    atoms = np.arange(b)
    for p, (i, j) in enumerate(site_pairs):
        for side, site in enumerate((i, j)):
            a = int(anchor_idx[site])
            for k in range(1, n_side_beads):  # side-chain bead graph distance k
                row = side * (n_side_beads - 1) + (k - 1)
                mask[p, row] = np.abs(atoms - a) + k >= bead_exclusion
    return mask


def estimate_clearance_q(
    backbone,
    library: SidechainLibrary,
    site_pairs,
    contact_radius: float,
    scaffold_radius: float,
    n_trials: int,
    rng: np.random.Generator,
    clearance_mask: np.ndarray | None = None,
) -> dict:
    """Estimate q[p,n] for terminal contacts by direct chain-pair sampling.

    Same trial: draw two random side chains, accept the trial as a contact if
    terminal midpoints are within contact_radius, then check all non-anchor
    side-chain beads (indices 1..L-1) against scaffold atoms where the mask is
    true.  q is left NaN when n_contact=0; use effective_L for fallback1.
    Returns q (P,N), n_contact (P,N) int, n_clear (P,N) int.
    """
    site_pairs = [tuple(map(int, p)) for p in site_pairs]
    anchors = backbone.anchors
    coords = backbone.coords
    n = len(anchors)
    b = coords.shape[1]
    l = library.n_beads
    if clearance_mask is None:
        clearance_mask = sequential_clearance_mask(backbone, l, site_pairs)
    clearance_mask = np.asarray(clearance_mask, dtype=bool)
    if clearance_mask.shape != (len(site_pairs), 2 * (l - 1), b):
        raise ValueError("clearance_mask must have shape (P,2*(L-1),B)")

    q = np.full((len(site_pairs), n), np.nan, dtype=np.float64)
    n_contact_all = np.zeros((len(site_pairs), n), dtype=np.int64)
    n_clear_all = np.zeros((len(site_pairs), n), dtype=np.int64)
    for p, (i, j) in enumerate(site_pairs):
        pick_i = rng.integers(0, library.n_chains, size=(n, n_trials))
        pick_j = rng.integers(0, library.n_chains, size=(n, n_trials))
        ri = random_rotations(n * n_trials, rng).reshape(n, n_trials, 3, 3)
        rj = random_rotations(n * n_trials, rng).reshape(n, n_trials, 3, 3)
        pi = np.einsum("ntij,ntlj->ntli", ri, library.local[pick_i]) + anchors[:, i][:, None, None, :]
        pj = np.einsum("ntij,ntlj->ntli", rj, library.local[pick_j]) + anchors[:, j][:, None, None, :]
        mi = 0.5 * (pi[:, :, -1] + pi[:, :, -2])
        mj = 0.5 * (pj[:, :, -1] + pj[:, :, -2])
        contact = np.sum((mi - mj) ** 2, axis=-1) <= contact_radius * contact_radius
        n_contact = contact.sum(axis=1).astype(np.int64)
        n_contact_all[p] = n_contact
        ci, ti = np.nonzero(contact)
        clear_count = np.zeros(n, dtype=np.int64)
        if len(ci):
            # order matches sequential_clearance_mask: left beads, then right beads
            carb = np.concatenate([pi[ci, ti, 1:, :], pj[ci, ti, 1:, :]], axis=1)  # (C,2(L-1),3)
            delta = carb[:, :, None, :] - coords[ci][:, None, :, :]          # (C,2(L-1),B,3)
            hit = np.sum(delta * delta, axis=-1) < scaffold_radius * scaffold_radius  # (C,2(L-1),B)
            blocked = np.any(hit & clearance_mask[p][None, :, :], axis=(1, 2))
            clear_count = np.bincount(ci[~blocked], minlength=n).astype(np.int64)
        n_clear_all[p] = clear_count
        pos = n_contact > 0
        q[p, pos] = clear_count[pos] / n_contact[pos]
    return {"q": q, "n_contact": n_contact_all, "n_clear": n_clear_all}
