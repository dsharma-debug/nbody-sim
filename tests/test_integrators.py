import numpy as np
import pytest

from nbody.integrators import INTEGRATORS, rk4, symplectic_euler, velocity_verlet
from nbody.physics import angular_momentum, momentum


def circular_orbit():
    """Sun (1000) + planet (1) on a circular orbit at r = 100, in the CoM frame."""
    pos = np.array([[0.0, 0.0], [100.0, 0.0]])
    vel = np.array([[0.0, 0.0], [0.0, np.sqrt(1000.0 / 100.0)]])
    mass = np.array([1000.0, 1.0])
    vel -= (mass @ vel) / mass.sum()
    return pos, vel, mass


def run(step, dt, t_end):
    pos, vel, mass = circular_orbit()
    for _ in range(round(t_end / dt)):
        pos, vel = step(pos, vel, mass, dt)
    return pos, vel, mass


@pytest.mark.parametrize("name, step", INTEGRATORS)
def test_momentum_conserved(name, step):
    # Every method here only ever adds dt * (sum of pairwise forces) = 0 to P.
    pos, vel, mass = run(step, dt=0.5, t_end=100)
    assert np.linalg.norm(momentum(vel, mass)) < 1e-10


@pytest.mark.parametrize("step", [symplectic_euler, velocity_verlet])
def test_symplectic_methods_conserve_angular_momentum(step):
    # Kicks change v along central forces, drifts move x along v: neither changes L.
    pos0, vel0, mass = circular_orbit()
    pos, vel, _ = run(step, dt=0.5, t_end=200)
    L0 = angular_momentum(pos0, vel0, mass)
    assert abs(angular_momentum(pos, vel, mass) - L0) < 1e-10 * abs(L0)


@pytest.mark.parametrize("name, step, expected_order", [
    ("Forward Euler", INTEGRATORS[0][1], 1),
    ("Symplectic Euler", INTEGRATORS[1][1], 1),
    ("Velocity Verlet", INTEGRATORS[2][1], 2),
    ("RK4", INTEGRATORS[3][1], 4),
])
def test_convergence_order(name, step, expected_order):
    # Global error ~ C * dt^p, so halving dt divides the error by 2^p:
    #   p = log2(err(dt) / err(dt/2)).
    # "Truth" is RK4 with a much smaller step.
    t_end = 40.0
    ref_pos, _, _ = run(rk4, dt=0.01, t_end=t_end)
    err_big = np.max(np.abs(run(step, dt=1.0, t_end=t_end)[0] - ref_pos))
    err_small = np.max(np.abs(run(step, dt=0.5, t_end=t_end)[0] - ref_pos))
    measured = np.log2(err_big / err_small)
    assert abs(measured - expected_order) < 0.25, f"{name}: measured order {measured:.2f}"
