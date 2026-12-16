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

    def zoom_at(self, screen_point, factor, min_scale=0.05, max_scale=50.0):   # STEP 10
        """Zoom by `factor`, keeping the world point under `screen_point` fixed.

        Remember which world point is under the cursor, change the scale, then
        shift the centre by however far that point moved.
        """
        anchor = self.screen_to_world(screen_point)
        self.scale = float(np.clip(self.scale * factor, min_scale, max_scale))
        self.center = self.center + anchor - self.screen_to_world(screen_point)

    def pan_pixels(self, dx, dy):                                  # STEP 10
        """Move the view by a mouse drag of (dx, dy) pixels: the scene follows the mouse."""
        self.center = self.center - np.array([dx, -dy]) / self.scale
