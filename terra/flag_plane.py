"""A sufficient geometry check for a single extruded layer with fixed y."""

from __future__ import annotations

import numpy as np

from .finite_dynamics import FiniteNewmark

# Each row follows a positive local axis of the Hex8, ordered x, z, y.
_LOW = np.array([[0, 3, 4, 7], [0, 1, 2, 3], [0, 1, 4, 5]])
_HIGH = np.array([[1, 2, 5, 6], [4, 5, 6, 7], [3, 2, 7, 6]])


class _PositiveLayer:
    """Certify positive trilinear Jacobians on an open ball around q.

    With y fixed on the two planes, the determinant reduces to a positive
    depth times the oriented area of the x and z derivatives. Each of these
    derivatives is a convex combination of four parallel-parametric edges.
    Testing the sixteen possible pairs therefore bounds the determinant
    everywhere, including between the two planes.
    """

    def __init__(self, points, cells, basis):
        self.low, self.high = cells[:, _LOW], cells[:, _HIGH]
        y = points[:, 1]
        self.depth = float(y.max() - y.min())
        if (
            not self.depth > 0
            or (y[self.low[:, 2]] != y.min()).any()
            or (y[self.high[:, 2]] != y.max()).any()
            or basis[:, :, 1].any()
        ):
            raise ValueError("layer check requires a single extrusion with fixed y")
        # The triangle inequality bounds the movement of every edge using
        # the maximum edge length in each normalized displacement mode.
        self.sensitivity = np.array(
            [np.linalg.norm(mode[self.high] - mode[self.low], axis=-1).max() for mode in basis]
        )
        self.center = None

    def near(self, q):
        return self.center is not None and self.sensitivity @ np.abs(q - self.center) < self.radius

    def certify(self, q, deformed):
        edges = deformed[self.high] - deformed[self.low]
        a, b = edges[:, 0], edges[:, 1]
        area = (a[:, :, None, 0] * b[:, None, :, 2] - a[:, :, None, 2] * b[:, None, :, 0]).min()
        length = np.linalg.norm(edges, axis=-1).max()
        if not (np.isfinite(area) and area * self.depth > 1e-9 * length**3):
            return False
        # For any pair of edges with norms <= L, moving each by at most
        # d changes its area by <= 2Ld + d². Since A <= L², d < A/(4L)
        # preserves more than 7A/16 of the strictly positive minimum A.
        # The guard above also leaves a large margin on the Jacobian scale.
        self.center = q.copy()
        self.radius = area / (4.0 * length)
        return True


class LayerNewmark(FiniteNewmark):
    """Finite Newmark with a second sufficient test before full quadrature."""

    def __init__(self, solid, dt, *, modes, enrich):
        super().__init__(solid, dt, modes=modes, enrich=enrich)
        self.layer = _PositiveLayer(solid.points, solid.cells, self.basis)

    def _check(self, q):
        if self._poly is not None and self._poly.certified(q):
            return
        if self.layer.near(q):
            return
        displacement = self.expand(q)
        if not self.layer.certify(q, self.solid.points + displacement):
            self.finite.gauss(displacement)
