import numpy as np

from nbody.physics import accelerations, accelerations_loop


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