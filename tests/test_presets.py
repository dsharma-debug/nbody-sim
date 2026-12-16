import numpy as np
import pytest

from nbody.integrators import velocity_verlet
from nbody.physics import accelerations, momentum
from nbody.presets import PRESETS, figure_eight


@pytest.mark.parametrize("name, build, scale", PRESETS)
def test_preset_shapes_and_com_frame(name, build, scale):
    pos, vel, mass = build()
    n = len(mass)
    assert pos.shape == (n, 2) and vel.shape == (n, 2)
    assert np.all(mass > 0)
    np.testing.assert_allclose(momentum(vel, mass), 0.0, atol=1e-9)        # no drift
    np.testing.assert_allclose(mass @ pos / mass.sum(), 0.0, atol=1e-9)    # CoM at origin


def test_figure_eight_is_periodic():
    # After one period (6.32591398 in G=m=1 units, scaled by sqrt(L^3/GM)) every
    # body should be back where it started. Uses NO softening: the published
    # initial conditions are for exact Newtonian gravity.
    pos0, vel, mass = figure_eight()
    period = 6.32591398 * np.sqrt(100.0**3 / 1000.0)        # ~200 time units

    def newton(p, m):
        return accelerations(p, m, eps=0.0)

    dt = period / 4000
    pos = pos0
    for _ in range(4000):
        pos, vel = velocity_verlet(pos, vel, mass, dt, accel=newton)
    assert np.max(np.abs(pos - pos0)) < 0.01 * 100.0        # within 1% of the size L
