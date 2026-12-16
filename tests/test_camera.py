import numpy as np

from nbody.camera import Camera


def test_origin_maps_to_screen_center():
    cam = Camera(1200, 800, scale=2.0)
    np.testing.assert_allclose(cam.world_to_screen(np.zeros(2)), [600.0, 400.0])


def test_y_axis_points_up():
    cam = Camera(1200, 800, scale=2.0)
    # a point ABOVE the origin in world space must have a SMALLER screen y
    assert cam.world_to_screen(np.array([0.0, 10.0]))[1] < 400.0


def test_screen_world_round_trip():
    cam = Camera(1200, 800, scale=2.0)
    cam.center = np.array([30.0, -50.0])   # a panned camera, not just the default
    world = np.array([[0.0, 0.0], [100.0, -25.5], [-300.0, 400.0]])
    np.testing.assert_allclose(cam.screen_to_world(cam.world_to_screen(world)), world)


# ---------------------------------------------------------------- STEP 10

def test_zoom_keeps_point_under_cursor_fixed():
    cam = Camera(1200, 800, scale=2.0)
    cursor = (900.0, 150.0)
    before = cam.screen_to_world(cursor)
    cam.zoom_at(cursor, 1.1 ** 5)
    assert cam.scale > 2.0
    np.testing.assert_allclose(cam.screen_to_world(cursor), before)


def test_pan_moves_scene_with_mouse():
    cam = Camera(1200, 800, scale=2.0)
    point = np.array([10.0, 20.0])
    s0 = cam.world_to_screen(point)
    cam.pan_pixels(30.0, -40.0)                       # drag right 30 px, up 40 px
    np.testing.assert_allclose(cam.world_to_screen(point), s0 + [30.0, -40.0])
