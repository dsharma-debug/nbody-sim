import numpy as np


class Trails:
    """Ring buffer of recent positions for every body, in world coordinates.

    Storage is one array of shape (length, N, 2): row k is a snapshot of all
    N positions. Pure NumPy (no pygame), so it can be tested headless.
    Slots never filled (e.g. for a body added recently) hold NaN.
    """

    def __init__(self, length):
        self.length = length
        self.clear()

    def clear(self):
        self.buf = np.full((self.length, 0, 2), np.nan)
        self.head = 0      # index of the slot that will be written next
        self.count = 0     # how many slots hold data (never more than length)

    def record(self, pos):
        """Store one snapshot of all positions, overwriting the oldest when full."""
        n = len(pos)
        if n != self.buf.shape[1]:
            # Bodies were added: widen the buffer; new columns start as NaN.
            # (Bodies are only ever appended for now; Step 10's merging will
            #  need a proper remove.)
            new_buf = np.full((self.length, n, 2), np.nan)
            keep = min(n, self.buf.shape[1])
            new_buf[:, :keep] = self.buf[:, :keep]
            self.buf = new_buf
        self.buf[self.head] = pos
        self.head = (self.head + 1) % self.length
        self.count = min(self.count + 1, self.length)

    def ordered(self):
        """Recorded snapshots, oldest first: shape (count, N, 2)."""
        idx = (self.head - self.count + np.arange(self.count)) % self.length
        return self.buf[idx]
