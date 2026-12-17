import numpy as np

from nbody.trails import Trails


def snapshot(k, n=2):
    """Fake positions for n bodies at 'time' k: body i sits at (k, i)."""
    return np.array([[float(k), float(i)] for i in range(n)])


def test_keeps_only_the_newest_in_order():
    t = Trails(length=3)
    for k in range(5):                       # record 0,1,2,3,4 into a buffer of 3
        t.record(snapshot(k))
    out = t.ordered()
    assert out.shape == (3, 2, 2)
    np.testing.assert_array_equal(out[:, 0, 0], [2, 3, 4])   # oldest -> newest


def test_partial_buffer():
    t = Trails(length=10)
    t.record(snapshot(0))
    t.record(snapshot(1))
    assert t.ordered().shape == (2, 2, 2)


def test_added_body_gets_nan_history():
    t = Trails(length=4)
    t.record(snapshot(0, n=2))
    t.record(snapshot(1, n=3))               # a third body appears
    out = t.ordered()
    assert out.shape == (2, 3, 2)
    assert np.isnan(out[0, 2]).all()         # no history before it existed
    np.testing.assert_array_equal(out[1, 2], [1, 2])
    np.testing.assert_array_equal(out[:, 0, 0], [0, 1])      # old bodies' history kept


def test_clear():
    t = Trails(length=4)
    t.record(snapshot(0))
    t.clear()
    assert t.count == 0


def test_remove_drops_merged_columns():                 # STEP 10
    t = Trails(length=4)
    t.record(snapshot(0, n=3))
    t.remove(np.array([True, False, True]))            # body 1 merged away
    out = t.ordered()
    assert out.shape == (1, 2, 2)
    np.testing.assert_array_equal(out[0, :, 1], [0, 2])  # bodies 0 and 2 kept, in order


def test_remove_before_any_snapshot_and_with_unrecorded_bodies():   # STEP 13c bug fix
    t = Trails(length=4)
    t.remove(np.array([True, False, True]))            # merge before the first record
    assert t.buf.shape[1] == 0
    t.record(snapshot(0, n=2))                         # 2 bodies recorded...
    t.remove(np.array([False, True, True]))            # ...3 exist (1 placed since): drop body 0
    assert t.buf.shape[1] == 1
    np.testing.assert_array_equal(t.ordered()[0, 0], [0, 1])   # old body 1 survives
