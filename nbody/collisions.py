"""Collisions: bodies that touch merge into one (perfectly inelastic)."""

import numpy as np

RADIUS_K = 0.5   # physical radius = RADIUS_K * mass^(1/3)  (constant density)


def physical_radius(mass):
    """Collision radius in WORLD units (not the drawn size in pixels)."""
    return RADIUS_K * np.cbrt(mass)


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
    r = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]
    dist2 = np.sum(r**2, axis=-1)                                  # (N, N)
    reach = physical_radius(mass)
    touching = dist2 < (reach[:, np.newaxis] + reach[np.newaxis, :])**2
    i_idx, j_idx = np.nonzero(np.triu(touching, k=1))              # pairs with i < j
    if len(i_idx) == 0:
        return pos, vel, mass, keep                                # common case: nothing to do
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
