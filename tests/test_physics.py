import numpy as np

from nbody.physics import (
    accelerations,
    accelerations_loop,
    angular_momentum,
    momentum,
    potential_energy,
    total_energy,
)


def random_system(n, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-100, 100, size=(n, 2))
    mass = rng.uniform(1, 50, size=n)
    return pos, mass


def test_vectorized_matches_loop():
    pos, mass = random_system(30)
    np.testing.assert_allclose(
        accelerations(pos, mass), accelerations_loop(pos, mass), rtol=1e-10, atol=1e-15
    )


def test_total_force_is_zero():
    pos, mass = random_system(30)
    np.testing.assert_allclose(mass @ accelerations(pos, mass), 0.0, atol=1e-10)


def test_two_body_exact():
    pos = np.array([[0.0, 0.0], [100.0, 0.0]])
    mass = np.array([1000.0, 1.0])
    np.testing.assert_allclose(accelerations(pos, mass, eps=0.0), [[1e-4, 0.0], [-0.1, 0.0]])


# ---------------------------------------------------------------- STEP 8

def test_circular_orbit_energy_by_hand():
    # Sun (M=1000) at rest, planet (m=1) at r=100 with v = sqrt(GM/r) = sqrt(10).
    # KE = 1/2 * 1 * 10 = 5,  PE = -1000 * 1 / 100 = -10,  so E = -5.
    pos = np.array([[0.0, 0.0], [100.0, 0.0]])
    vel = np.array([[0.0, 0.0], [0.0, np.sqrt(10.0)]])
    mass = np.array([1000.0, 1.0])
    assert np.isclose(total_energy(pos, vel, mass, eps=0.0), -5.0)


def test_force_is_minus_gradient_of_potential():
    # m_i * a_i must equal -dU/dx_i. Check with central finite differences,
    # WITH softening on: this proves force and energy use the same softening.
    pos, mass = random_system(8, seed=1)
    force = mass[:, np.newaxis] * accelerations(pos, mass)
    h = 1e-5
    grad = np.zeros_like(pos)
    for i in range(len(mass)):
        for k in range(2):
            plus, minus = pos.copy(), pos.copy()
            plus[i, k] += h
            minus[i, k] -= h
            grad[i, k] = (potential_energy(plus, mass) - potential_energy(minus, mass)) / (2 * h)
    np.testing.assert_allclose(force, -grad, rtol=1e-6, atol=1e-9)


def test_momentum_and_angular_momentum_by_hand():
    pos = np.array([[1.0, 0.0], [0.0, 2.0]])
    vel = np.array([[0.0, 3.0], [4.0, 0.0]])
    mass = np.array([2.0, 1.0])
    np.testing.assert_allclose(momentum(vel, mass), [4.0, 6.0])
    # L = 2*(1*3 - 0*0) + 1*(0*0 - 2*4) = 6 - 8 = -2
    assert np.isclose(angular_momentum(pos, vel, mass), -2.0)
