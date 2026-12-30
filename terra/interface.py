"""Work-conjugate motion and force transfer at moving quadrature points.

A marker follows a material point of a four-node solid face. H maps structural
fields to markers. Its transpose takes *integrated forces* (newtons) back to
nodes. The same map is used in both directions, also on deformed faces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix


class FlowAdapter:
    """A wall adapter that stages, commits and rolls back its wrapped flow."""

    @property
    def terra_transaction_owner(self):
        """Identity of the shared transaction, even through nested adapters."""
        return getattr(self.flow, "terra_transaction_owner", self.flow)


def vectors(values, n, what):
    a = np.asarray(values, dtype=float)
    if a.shape != (n, 3) or not np.isfinite(a).all():
        raise ValueError(f"{what} must be a finite ({n}, 3) array")
    return a


@dataclass(frozen=True)
class Wall:
    position: np.ndarray
    velocity: np.ndarray
    area: np.ndarray
    normal: np.ndarray  # outward from the solid


class Interface:
    """Bilinear quadrilateral surface patch with outward winding.

    Pass each quad once in cyclic order, looking counterclockwise from outside
    the solid. By default use one marker per quad. With subdivision=(p,q)
    integrate p*q subfaces by midpoint quadrature. For custom quadrature pass
    rows (face_index, xi, eta, weight) with both parameters in [0,1].
    The weights on each unit square must sum to one.
    """

    def __init__(self, points, faces, *, subdivision=(1, 1), quadrature=None):
        self.points = vectors(points, len(points), "reference points").copy()
        f = np.asarray(faces)
        if (
            f.ndim != 2
            or f.shape[1] != 4
            or not len(f)
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= len(points)
        ):
            raise ValueError("faces must contain four valid integer node IDs per row")
        canonical = np.sort(f, axis=1)
        if np.any(np.diff(canonical, axis=1) == 0) or len(np.unique(canonical, axis=0)) != len(f):
            raise ValueError("duplicate quadrilateral or repeated corner")
        self.faces = f.copy()
        if quadrature is None:
            p, q = subdivision
            if any(
                isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i <= 0
                for i in (p, q)
            ):
                raise ValueError("subdivision counts must be positive integers")
            i, j, k = np.indices((len(f), p, q)).reshape(3, -1)
            a, b = (j + 0.5) / p, (k + 0.5) / q
            w = np.full(len(i), 1.0 / (p * q))
        else:
            quadrature = np.asarray(quadrature, dtype=float)
            if (
                quadrature.ndim != 2
                or quadrature.shape[1] != 4
                or not np.isfinite(quadrature).all()
            ):
                raise ValueError("quadrature rows require face, xi, eta, weight")
            idx, a, b, w = quadrature.T
            if (
                np.any(idx < 0)
                or np.any(idx >= len(f))
                or np.any(idx % 1)
                or np.any(a < 0)
                or np.any(a > 1)
                or np.any(b < 0)
                or np.any(b > 1)
                or np.any(w <= 0)
            ):
                raise ValueError("invalid quadrature point")
            i = idx.astype(int)
            if not np.allclose(np.bincount(i, weights=w, minlength=len(f)), 1, atol=1e-12, rtol=0):
                raise ValueError("quadrature weights must sum to 1 on each face")
        self.face_ids = i
        self._w = w.copy()
        self.count = len(i)
        columns = f[i].ravel()
        indptr = np.arange(0, len(columns) + 1, 4)

        def matrix(*data):
            v = np.column_stack(data).ravel()
            return csr_matrix((v, columns, indptr), shape=(len(i), len(points)))

        self.H = matrix((1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b)
        self._HT = self.H.T.tocsr()
        self._da = matrix(b - 1, 1 - b, b, -b)
        self._db = matrix(a - 1, -a, a, 1 - a)
        self.reference = self.H @ self.points
        self.area, self.normal = self._geometry(self.points)

    def _geometry(self, x):
        da, db = self._da @ x, self._db @ x
        jac = np.cross(da, db)
        scale = np.linalg.norm(jac, axis=1)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("singular interface face")
        return scale * self._w, jac / scale[:, None]

    def wall(self, u, v):
        x = self.points + vectors(u, len(self.points), "displacement")
        area, normal = self._geometry(x)
        if np.any(np.einsum("ij,ij->i", normal, self.normal) <= 0):
            raise ValueError("inverted interface or rotation outside small-strain model")
        return Wall(self.H @ x, self.H @ vectors(v, len(x), "velocity"), area, normal)

    def distribute(self, forces):
        """Transfer resultant forces on the solid, in newtons per marker."""
        return self._HT @ vectors(forces, self.count, "marker forces")

    def pressure(self, pressure, *, wall: Optional[Wall] = None, shear=None):
        """Return nodal forces from gauge pressure and optional shear in Pa.

        Positive pressure pushes *into* the solid, including on cavity walls.
        Shear, when supplied, is the traction of the fluid on the solid.
        """
        s = self if wall is None else wall
        p = np.broadcast_to(np.asarray(pressure, dtype=float), (self.count,))
        traction = -p[:, None] * s.normal
        if shear is not None:
            traction += vectors(shear, self.count, "shear traction")
        return self.distribute(traction * s.area[:, None])

    def balance(self, u, v, forces):
        """Return mapping defects at the same geometry and velocity, in SI."""
        x = self.points + vectors(u, len(self.points), "displacement")
        v = vectors(v, len(x), "velocity")
        forces = vectors(forces, self.count, "marker forces")
        f = self.distribute(forces)
        return {
            "force_N": np.sum(f, axis=0) - np.sum(forces, axis=0),
            "moment_Nm": np.cross(x, f).sum(axis=0) - np.cross(self.H @ x, forces).sum(axis=0),
            "power_W": float((v * f).sum() - ((self.H @ v) * forces).sum()),
        }
