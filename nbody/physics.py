import numpy as np

G = 1.0           # gravitational constant (simulation units)
SOFTENING = 1.0   # Plummer softening length epsilon


def accelerations_loop(pos, mass, G=G, eps=SOFTENING):
    """Reference O(N^2) gravity with explicit loops. Slow, but easy to verify.

    pos:  (N, 2) positions
    mass: (N,)   masses
    returns (N, 2) accelerations
    """
    n = len(mass)
    acc = np.zeros_like(pos)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue                      # a body doesn't pull on itself
            r = pos[j] - pos[i]               # vector from body i toward body j
            dist2 = r @ r + eps**2            # softened squared distance
            acc[i] += G * mass[j] * r / dist2**1.5
    return acc

def accelerations(pos, mass, G=G, eps=SOFTENING):
    """Vectorized O(N^2) gravity using broadcasting. Same result as accelerations_loop."""
    r = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]   # (N, N, 2): r[i, j] = pos[j] - pos[i]
    dist2 = np.sum(r**2, axis=-1) + eps**2              # (N, N) softened squared distances
    np.fill_diagonal(dist2, np.inf)                     # self-pairs: 1/inf -> 0 contribution
    weights = mass[np.newaxis, :] * dist2**-1.5         # (N, N): m_j / d_ij^3
    return G * np.sum(weights[:, :, np.newaxis] * r, axis=1)   # sum over j -> (N, 2)

# ---------------------------------------------------------------- STEP 8
# Conserved quantities. Exact physics keeps all of these constant, so any
# change over time is numerical error from the integrator.

def kinetic_energy(vel, mass):
    """KE = 1/2 * sum_i m_i |v_i|^2"""
    return 0.5 * np.sum(mass * np.sum(vel**2, axis=1))


def potential_energy(pos, mass, G=G, eps=SOFTENING):
    """Softened PE = -G * sum_{i<j} m_i m_j / sqrt(|r_ij|^2 + eps^2).

    Uses the SAME softening as accelerations(), so the force is exactly
    minus the gradient of this energy (tested in test_physics.py).
    """
    r = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]
    dist = np.sqrt(np.sum(r**2, axis=-1) + eps**2)       # (N, N)
    np.fill_diagonal(dist, np.inf)                       # no self-energy
    pair = mass[:, np.newaxis] * mass[np.newaxis, :] / dist
    return -0.5 * G * np.sum(pair)                       # 0.5: each pair counted twice


def total_energy(pos, vel, mass, G=G, eps=SOFTENING):
    return kinetic_energy(vel, mass) + potential_energy(pos, mass, G, eps)


def momentum(vel, mass):
    """Total linear momentum P = sum_i m_i v_i, shape (2,)."""
    return mass @ vel


def angular_momentum(pos, vel, mass):
    """Total angular momentum about the origin (z-component in 2D):
    L = sum_i m_i (x_i * vy_i - y_i * vx_i)
    """
    return np.sum(mass * (pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]))
