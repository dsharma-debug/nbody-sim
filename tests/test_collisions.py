import numpy as np

from nbody.collisions import merge_collisions, physical_radius


def test_far_apart_bodies_are_untouched():
    pos = np.array([[0.0, 0.0], [100.0, 0.0]])
    vel = np.array([[1.0, 0.0], [0.0, 1.0]])
    mass = np.array([10.0, 1.0])
    new_pos, new_vel, new_mass, keep = merge_collisions(pos, vel, mass)
    assert keep.all()
    np.testing.assert_array_equal(new_pos, pos)


def test_merge_conserves_mass_and_momentum_and_puts_body_at_com():
    pos = np.array([[0.0, 0.0], [1.0, 0.0], [500.0, 0.0]])   # bodies 0 and 1 touch
    vel = np.array([[1.0, 0.0], [-2.0, 3.0], [0.0, 0.0]])
    mass = np.array([3.0, 1.0, 7.0])
    new_pos, new_vel, new_mass, keep = merge_collisions(pos, vel, mass)
    np.testing.assert_array_equal(keep, [True, False, True])   # 1 absorbed into 0
    assert np.isclose(new_mass.sum(), mass.sum())
    np.testing.assert_allclose(new_mass @ new_vel, mass @ vel)   # momentum
    np.testing.assert_allclose(new_pos[0], [0.25, 0.0])         # (3*0 + 1*1) / 4
    np.testing.assert_allclose(new_pos[1], [500.0, 0.0])        # bystander unchanged


def test_touching_threshold_is_sum_of_radii():
    mass = np.array([8.0, 8.0])                    # radius 0.5 * 8^(1/3) = 1.0 each
    reach = 2 * physical_radius(8.0)
    just_apart = np.array([[0.0, 0.0], [reach * 1.01, 0.0]])
    just_touch = np.array([[0.0, 0.0], [reach * 0.99, 0.0]])
    vel = np.zeros((2, 2))
    assert merge_collisions(just_apart, vel, mass)[3].all()
    assert not merge_collisions(just_touch, vel, mass)[3].all()


def test_inputs_not_modified():
    pos = np.array([[0.0, 0.0], [0.1, 0.0]])
    vel = np.zeros((2, 2))
    mass = np.array([1.0, 1.0])
    merge_collisions(pos, vel, mass)
    np.testing.assert_array_equal(pos, [[0.0, 0.0], [0.1, 0.0]])


# ---------------------------------------------------------------- STEP 13c

from nbody.collisions import candidate_pairs     # noqa: E402


def test_candidate_pairs_match_brute_force():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 100, 400)
    i, j = candidate_pairs(x, window=1.5)
    got = set(zip(i.tolist(), j.tolist()))
    want = {(a, b) for a in range(400) for b in range(a + 1, 400) if abs(x[a] - x[b]) < 1.5}
    assert got == want


def test_sweep_and_prune_merges_same_as_all_pairs():
    # Dense random cluster with many touching pairs: compare with an O(N^2) reference.
    rng = np.random.default_rng(5)
    pos = rng.uniform(-20, 20, size=(300, 2))
    vel = rng.normal(size=(300, 2))
    mass = rng.uniform(1, 30, size=300)
    reach = physical_radius(mass)
    keep_ref = np.ones(300, dtype=bool)
    for a in range(300):                                     # reference: scan i < j in order
        for b in range(a + 1, 300):
            if keep_ref[a] and keep_ref[b] and \
                    np.sum((pos[a] - pos[b])**2) < (reach[a] + reach[b])**2:
                keep_ref[b] = False
    keep = merge_collisions(pos, vel, mass)[3]
    assert (~keep).sum() > 10                                # the test really exercises merges
    np.testing.assert_array_equal(keep, keep_ref)
