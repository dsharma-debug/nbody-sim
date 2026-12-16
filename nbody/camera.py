import numpy as np


class Camera:
    """Maps world coordinates (physics units, y up) to screen pixels (y down)."""

    def __init__(self, screen_w, screen_h, scale=1.0):
        self.half = np.array([screen_w / 2, screen_h / 2])  # screen center in pixels
        self.center = np.zeros(2)   # world point shown at the middle of the screen
        self.scale = scale          # pixels per world unit (zoom)

    def world_to_screen(self, world):
        """world: shape (2,) or (N, 2). Returns pixel coordinates, same shape."""
        offset = (world - self.center) * self.scale
        return self.half + offset * np.array([1, -1])

    def screen_to_world(self, screen):                             # STEP 6
        """Inverse of world_to_screen. screen: pixel coords, shape (2,) or (N, 2)."""
        offset = (np.asarray(screen, dtype=float) - self.half) * np.array([1, -1])
        return self.center + offset / self.scale
