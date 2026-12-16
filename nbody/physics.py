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