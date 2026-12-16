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


# ---------------------------------------------------------------- STEP 13b: forces

def _expand(start, count):
    """For pairs whose first member owns the slice order[start : start+count],
    return (pair_id, tree_position) for every body in those slices.
    Vectorised replacement for:  for p: for k in range(count[p]): yield p, start[p] + k
    """
    pair_id = np.repeat(np.arange(len(count)), count)
    first = np.repeat(np.cumsum(count) - count, count)       # where each pair's run begins
    return pair_id, start[pair_id] + (np.arange(count.sum()) - first)


def accelerations_bh(pos, mass, G=1.0, eps=1.0, theta=0.5, leaf_size=8):
    """Barnes-Hut accelerations. Same signature/result shape as physics.accelerations.

    Group walk: each LEAF walks the tree once on behalf of all its bodies, and
    the walk runs level by level for ALL leaves at once, so the only Python
    loop is over tree depth (~15 levels). A node is accepted as a single point
    mass when it is far from the WHOLE leaf box:

        side(node) < theta * d,   d = distance from node's centre of mass to the leaf box

    and it does not contain the leaf (a node containing the leaf would include
    the leaf's own bodies). theta = 0 accepts nothing -> exact direct sum.
    """
    n = len(mass)
    acc = np.zeros_like(pos)
    if n < 2:
        return acc
    tree = QuadTree(pos, mass, leaf_size=leaf_size)
    size = tree.end - tree.start

    leaves = np.flatnonzero(tree.is_leaf)
    L = leaves                                   # frontier: pairs (leaf L, node N) to decide
    N = np.zeros(len(leaves), dtype=int)         # every leaf starts at the root (node 0)
    far_L, far_N, near_L, near_N = [], [], [], []
    while len(L):
        offset = np.abs(tree.center[N] - tree.center[L])
        contains = np.all(offset <= tree.half[N, None] - tree.half[L, None] + 1e-12, axis=1)
        gap = np.maximum(np.abs(tree.com[N] - tree.center[L]) - tree.half[L, None], 0.0)
        d = np.hypot(gap[:, 0], gap[:, 1])                     # com -> nearest point of leaf box
        accept = ~contains & (2 * tree.half[N] < theta * d)
        far_L.append(L[accept]); far_N.append(N[accept])
        rest = ~accept
        hit_leaf = rest & tree.is_leaf[N]                      # too close and can't open: direct
        near_L.append(L[hit_leaf]); near_N.append(N[hit_leaf])
        opened = rest & ~tree.is_leaf[N]                       # too close: visit the children
        kids = tree.children[N[opened]]                        # (k, 4), -1 = empty quadrant
        L = np.repeat(L[opened], 4)[kids.ravel() >= 0]
        N = kids.ravel()[kids.ravel() >= 0]
    far_L, far_N = np.concatenate(far_L), np.concatenate(far_N)
    near_L, near_N = np.concatenate(near_L), np.concatenate(near_N)

    # Far field: every body i in leaf L feels node N as one point mass at its CoM.
    p, t = _expand(tree.start[far_L], size[far_L])
    i, node = tree.order[t], far_N[p]
    r = tree.com[node] - pos[i]
    w = G * tree.node_mass[node] * (np.sum(r**2, axis=1) + eps**2) ** -1.5
    acc[:, 0] += np.bincount(i, weights=w * r[:, 0], minlength=n)
    acc[:, 1] += np.bincount(i, weights=w * r[:, 1], minlength=n)

    # Near field: direct sum between every body of leaf L and every body of leaf N.
    p, t = _expand(tree.start[near_L], size[near_L])          # (pair, body i)
    i, other = tree.order[t], near_N[p]
    q, t2 = _expand(tree.start[other], size[other])           # (body-pair, body j)
    i, j = i[q], tree.order[t2]
    keep = i != j                                             # no self-force
    i, j = i[keep], j[keep]
    r = pos[j] - pos[i]
    w = G * mass[j] * (np.sum(r**2, axis=1) + eps**2) ** -1.5
    acc[:, 0] += np.bincount(i, weights=w * r[:, 0], minlength=n)
    acc[:, 1] += np.bincount(i, weights=w * r[:, 1], minlength=n)
    return acc
