"""Barnes-Hut tree code (stretch goal).

Step 13a: build the quadtree.

The tree recursively splits a square into 4 equal quadrants until each square
(node) holds at most `leaf_size` bodies. Every node stores the total mass and
centre of mass of everything inside it, so later a distant group of bodies can
be treated as ONE point mass.

Storage trick: bodies are reordered ("tree order") so that every node owns a
CONTIGUOUS slice order[start:end]. A node's bodies are then just a slice, so
leaf interactions in Step 13b can be done with vectorised NumPy.

Pure NumPy, no pygame.
"""

import numpy as np

# Quadrant numbering: q = (x >= cx) + 2 * (y >= cy)
#   2 = NW | 3 = NE
#   -------+-------
#   0 = SW | 1 = SE
QUADRANT_SIGNS = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=float)


class QuadTree:
    def __init__(self, pos, mass, leaf_size=8, max_depth=40):
        self.pos = pos
        self.mass = mass
        self.leaf_size = leaf_size
        self.max_depth = max_depth
        self.order = np.arange(len(mass))     # becomes a permutation: tree order

        # Per-node data, collected in lists during the build, then frozen to arrays.
        self._center, self._half, self._mass, self._com = [], [], [], []
        self._start, self._end, self._children = [], [], []

        lo, hi = pos.min(axis=0), pos.max(axis=0)
        center = (lo + hi) / 2
        half = max((hi - lo).max() / 2, 1e-9) * (1 + 1e-9)   # root square encloses everything
        self._build(0, len(mass), center, half, depth=0)

        self.center = np.array(self._center)              # (M, 2) square centres
        self.half = np.array(self._half)                  # (M,)   half side lengths
        self.node_mass = np.array(self._mass)             # (M,)   total mass inside
        self.com = np.array(self._com)                    # (M, 2) centre of mass inside
        self.start = np.array(self._start)                # (M,)   slice of self.order
        self.end = np.array(self._end)
        self.children = np.array(self._children)          # (M, 4) node ids, -1 = none
        self.is_leaf = (self.children == -1).all(axis=1)

    @property
    def n_nodes(self):
        return len(self.half)

    def _build(self, start, end, center, half, depth):
        """Create the node for bodies order[start:end]; recurse into quadrants. Returns node id."""
        idx = self.order[start:end]
        m = self.mass[idx]
        node = len(self._half)
        self._center.append(center)
        self._half.append(half)
        self._mass.append(m.sum())
        self._com.append(m @ self.pos[idx] / m.sum())
        self._start.append(start)
        self._end.append(end)
        self._children.append([-1, -1, -1, -1])

        # Leaf: few enough bodies, or too deep (e.g. bodies at the same point).
        if end - start <= self.leaf_size or depth >= self.max_depth:
            return node

        # Partition this slice into the 4 quadrants (stable sort by quadrant number).
        p = self.pos[idx]
        quadrant = (p[:, 0] >= center[0]).astype(int) + 2 * (p[:, 1] >= center[1])
        self.order[start:end] = idx[np.argsort(quadrant, kind="stable")]
        counts = np.bincount(quadrant, minlength=4)

        child_start = start
        for q in range(4):
            if counts[q]:
                child_center = center + 0.5 * half * QUADRANT_SIGNS[q]
                child = self._build(child_start, child_start + counts[q],
                                    child_center, half / 2, depth + 1)
                self._children[node][q] = child
            child_start += counts[q]
        return node

    def bodies(self, node):
        """Indices (into pos/mass) of the bodies inside `node`."""
        return self.order[self.start[node]:self.end[node]]
