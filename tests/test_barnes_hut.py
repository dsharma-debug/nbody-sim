import numpy as np
import pytest

from nbody.barnes_hut import QuadTree


def random_bodies(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 100, size=(n, 2)), rng.uniform(0.5, 5.0, size=n)


# ---------------------------------------------------------------- STEP 13a: tree build

@pytest.mark.parametrize("n", [1, 7, 100, 1000])
def test_every_body_in_exactly_one_leaf(n):
    pos, mass = random_bodies(n)
    tree = QuadTree(pos, mass, leaf_size=8)
    assert sorted(tree.order) == list(range(n))                 # order is a permutation
    leaf_bodies = np.concatenate([tree.bodies(k) for k in np.flatnonzero(tree.is_leaf)])
    assert sorted(leaf_bodies) == list(range(n))                # each body in one leaf
    assert all(len(tree.bodies(k)) <= 8 for k in np.flatnonzero(tree.is_leaf))


def test_root_holds_total_mass_and_centre_of_mass():
    pos, mass = random_bodies(500)
    tree = QuadTree(pos, mass)
    assert np.isclose(tree.node_mass[0], mass.sum())
    np.testing.assert_allclose(tree.com[0], mass @ pos / mass.sum())


def test_parent_mass_is_sum_of_children_and_bodies_inside_boxes():
    pos, mass = random_bodies(800, seed=3)
    tree = QuadTree(pos, mass, leaf_size=4)
    for k in range(tree.n_nodes):
        inside = pos[tree.bodies(k)]
        assert np.all(np.abs(inside - tree.center[k]) <= tree.half[k] * (1 + 1e-9))
        kids = tree.children[k][tree.children[k] >= 0]
        if len(kids):
            assert np.isclose(tree.node_mass[kids].sum(), tree.node_mass[k])


def test_coincident_bodies_do_not_recurse_forever():
    pos = np.zeros((50, 2))                       # all at the same point
    tree = QuadTree(pos, np.ones(50), leaf_size=4, max_depth=10)
    assert tree.n_nodes <= 11                     # stops at max_depth instead of looping


# ---------------------------------------------------------------- STEP 13b: forces

from nbody.barnes_hut import accelerations_bh          # noqa: E402
from nbody.physics import accelerations                # noqa: E402


@pytest.mark.parametrize("n", [1, 2, 9, 300])
def test_theta_zero_is_exact_direct_sum(n):
    # theta = 0 never accepts a far node, so every pair is summed directly.
    pos, mass = random_bodies(n, seed=n)
    np.testing.assert_allclose(accelerations_bh(pos, mass, theta=0.0),
                               accelerations(pos, mass), rtol=1e-10, atol=1e-14)


def relative_force_error(theta, n=2000):
    pos, mass = random_bodies(n, seed=7)
    exact = accelerations(pos, mass)
    approx = accelerations_bh(pos, mass, theta=theta)
    return np.linalg.norm(approx - exact, axis=1) / np.linalg.norm(exact, axis=1)


def test_theta_half_is_accurate():
    # Monopole-only Barnes-Hut gives ~1% force error at theta ~ 0.5.
    err = relative_force_error(0.5)
    assert np.median(err) < 1.5e-2 and np.percentile(err, 99) < 1e-1


def test_error_scales_like_theta_squared():
    # Monopole error ~ (s/d)^2: the dipole term vanishes about the centre of
    # mass, so the leading error is the quadrupole. log-log slope should be ~2.
    thetas = np.array([1.0, 0.7, 0.5, 0.35, 0.25])
    medians = np.array([np.median(relative_force_error(t)) for t in thetas])
    assert np.all(np.diff(medians) < 0)                       # smaller theta, smaller error
    slope = np.polyfit(np.log(thetas), np.log(medians), 1)[0]
    assert 1.7 < slope < 2.8
