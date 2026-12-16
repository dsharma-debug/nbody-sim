import numpy as np


class SimState:
    """All body data, stored as parallel NumPy arrays (row i = body i)."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.pos = np.zeros((0, 2))   # positions,  shape (N, 2)
        self.vel = np.zeros((0, 2))   # velocities, shape (N, 2)
        self.mass = np.zeros(0)       # masses,     shape (N,)
        self.time = 0.0               # simulation time elapsed

    @property
    def n(self):
        """Number of bodies."""
        return len(self.mass)

    def add_body(self, pos, vel, mass):
        self.pos = np.vstack([self.pos, pos])
        self.vel = np.vstack([self.vel, vel])
        self.mass = np.append(self.mass, mass)