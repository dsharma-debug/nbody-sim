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
