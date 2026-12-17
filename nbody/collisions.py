"""Collisions: bodies that touch merge into one (perfectly inelastic)."""

import numpy as np

RADIUS_K = 0.5   # physical radius = RADIUS_K * mass^(1/3)  (constant density)


def physical_radius(mass):
    """Collision radius in WORLD units (not the drawn size in pixels)."""
    return RADIUS_K * np.cbrt(mass)


def candidate_pairs(x, window):                                  # STEP 13c
    """All pairs (i, j), i < j, with |x_i - x_j| < window ("sweep and prune").

    Sort by x; for each body the partners are the next few bodies in sorted
    order, up to x + window (found with searchsorted). Cost O(N log N + pairs)
    instead of O(N^2) for any spread-out system.
    """
    n = len(x)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    end = np.searchsorted(xs, xs + window, side="left")           # exclusive window end
    count = np.maximum(end - np.arange(n) - 1, 0)                  # partners after each body
    a = np.repeat(np.arange(n), count)
    first = np.repeat(np.cumsum(count) - count, count)
    b = a + 1 + (np.arange(count.sum()) - first)
    i, j = order[a], order[b]
    return np.minimum(i, j), np.maximum(i, j)


def merge_collisions(pos, vel, mass):
    """Merge every pair of touching bodies: |x_i - x_j| < R_i + R_j.

    The merged body has the total mass, sits at the pair's centre of mass and
    moves with the centre-of-mass velocity:
        m = m_i + m_j,   x = (m_i x_i + m_j x_j) / m,   v = (m_i v_i + m_j v_j) / m
    so mass and linear momentum are conserved exactly. Kinetic energy of the
    relative motion is lost (turned into "heat"), as in a real collision.

    Body j is always absorbed into the lower index i, so survivors keep their
    order. Returns (pos, vel, mass, keep) where keep[k] says whether old body k
    survived (the app uses it to drop the right trail columns).
    """
    n = len(mass)
    keep = np.ones(n, dtype=bool)
    if n < 2:
        return pos, vel, mass, keep
    reach = physical_radius(mass)
    # STEP 13c: was an O(N^2) distance matrix. Sweep and prune instead: only pairs
    # whose x-coordinates are within 2 * max radius can touch, so test only those.
    i_idx, j_idx = candidate_pairs(pos[:, 0], 2 * reach.max())
    d = pos[j_idx] - pos[i_idx]
    touching = np.sum(d**2, axis=1) < (reach[i_idx] + reach[j_idx])**2
    i_idx, j_idx = i_idx[touching], j_idx[touching]
    if len(i_idx) == 0:
        return pos, vel, mass, keep                                # common case: nothing to do
    first = np.lexsort((j_idx, i_idx))                             # same order as the old
    i_idx, j_idx = i_idx[first], j_idx[first]                      # triu scan: by i, then j
    pos, vel, mass = pos.copy(), vel.copy(), mass.copy()           # stay a pure function
    for i, j in zip(i_idx, j_idx):
        if not (keep[i] and keep[j]):
            continue          # one of them was already absorbed this step; next step handles it
        m = mass[i] + mass[j]
        pos[i] = (mass[i] * pos[i] + mass[j] * pos[j]) / m
        vel[i] = (mass[i] * vel[i] + mass[j] * vel[j]) / m
        mass[i] = m
        keep[j] = False
    return pos[keep], vel[keep], mass[keep], keep
