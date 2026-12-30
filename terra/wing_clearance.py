"""Local separation checks and optional internal support in a structured wing.

Ordering through the section is necessary in this small-motion model. This
check does not model contact or detect collisions between unrelated columns.
"""

from __future__ import annotations

import numpy as np

from .mesh import skin


def retained(shape, spars=(), ribs=()):
    """Protect solid webs identified by zero-based chord or span cell index."""
    solid = skin(shape).reshape(shape)
    for positions, axis, label in ((spars, 0, "spars"), (ribs, 1, "ribs")):
        if (
            not isinstance(positions, (list, tuple))
            or not all(type(i) is int and 0 <= i < shape[axis] for i in positions)
            or len(set(positions)) != len(positions)
        ):
            raise ValueError(f"{label} must be unique zero-based cell indices inside the wing")
        np.moveaxis(solid, axis, 0)[list(positions)] = True
    return solid.ravel()


class WingClearance:
    """Check all retained through-thickness intervals, including empty space.

    Relative displacements are projected on the undeformed section normal.
    The guard is deliberately restricted to cut wings. No global rotations
    beyond a right angle or post-contact motion are admissible.
    """

    def __init__(self, mesh, surface=None):
        ids = mesh.indices
        if np.any(ids[:, :, [0, -1]] < 0):
            raise ValueError("wing clearance needs a complete outer skin")
        i, j, k = np.where(ids >= 0)
        # np.where advances k first. Skip the jump to the next column.
        self.lo = ids[i, j, k][:-1][k[1:] != 0]
        self.hi = ids[i, j, k][1:][k[1:] != 0]
        self.ijk = np.column_stack([i, j, k])[:-1][k[1:] != 0]
        d = mesh.points[self.hi] - mesh.points[self.lo]
        self.direction = d / np.sum(d * d, axis=1)[:, None]
        self.map = None
        if hasattr(surface, "profile_pairs"):
            lo, hi = surface.profile_pairs
            self.map = surface.H[hi] - surface.H[lo]
            d = self.map @ mesh.points
            self.profile_direction = d / np.sum(d * d, axis=1)[:, None]

    def ratios(self, u):
        """One at rest and zero at closure, with original column ordering."""
        return 1 + np.einsum("ij,ij->i", u[self.hi] - u[self.lo], self.direction)

    def __call__(self, u):
        q = self.ratios(u)
        j = q.argmin()
        gap = q[j]
        where = f"solid column above node {tuple(map(int, self.ijk[j]))}"
        if self.map is not None:
            a = 1 + np.einsum("ij,ij->i", self.map @ u, self.profile_direction)
            m = a.argmin()
            if a[m] < gap or not np.isfinite(a[m]):
                gap = a[m]
                where = f"fluid profile pair {m}"
        if not np.isfinite(gap) or gap <= 0:
            raise ValueError(f"wing clearance lost at {where} (relative separation {gap:.6g})")
        return float(gap)
