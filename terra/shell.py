"""Virtual work of a geometrically nonlinear, unshearable midsurface.

A structured plate uses a Green membrane metric at each cell corner and the
second fundamental form at vertices. All forces, including changes of the
normal, follow by transposing the discrete virtual strain map. A two-state
version satisfies a work identity across a finite step without damping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .interface import Interface, Wall, vectors


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _axis(n, h):
    """Centred interior, second-order slope and a one-sided edge curvature."""
    i = np.arange(n + 1)
    col = np.clip(i, 1, n - 1)[:, None] + np.arange(-1, 2)
    ptr = 3 * np.arange(n + 2)

    def mat(a):
        return sparse.csr_matrix((a.ravel(), col.ravel(), ptr), shape=(n + 1, n + 1))

    d1 = np.tile([-1.0, 0.0, 1.0], (n + 1, 1))
    d1[0] = [-3, 4, -1]
    d1[-1] = [1, -4, 3]
    return mat(d1 / (2 * h)), mat(np.tile([1.0, -2.0, 1.0], (n + 1, 1)) / h**2)


def _kinematics(n, h, faces):
    # At each corner use the two incident edges with increasing orientation.
    p = (n + 1) ** 2
    rows = 4 * len(faces)

    def diff(a, b):
        ids = faces[:, np.column_stack([a, b]).ravel()].ravel()
        return sparse.csr_matrix(
            (np.tile([-1 / h, 1 / h], rows), ids, 2 * np.arange(rows + 1)), shape=(rows, p)
        )

    x = diff([0, 0, 3, 3], [1, 1, 2, 2])
    y = diff([0, 1, 1, 0], [3, 2, 2, 3])
    d, dd = _axis(n, h)
    eye = sparse.eye(n + 1, format="csr")
    k = sparse.kron
    return sparse.vstack(
        [x, y, k(d, eye), k(eye, d), k(dd, eye), k(eye, dd), 2 * k(d, d)], format="csr"
    )


@dataclass(frozen=True)
class Geometry:
    edges: np.ndarray
    tangent: np.ndarray
    second: np.ndarray
    cross: np.ndarray
    scale: np.ndarray
    normal: np.ndarray
    metric: np.ndarray
    curvature: np.ndarray
    edge_vectors: np.ndarray
    edge_lengths: np.ndarray
    unit_edges: np.ndarray
    turn_cosine: np.ndarray


@dataclass(frozen=True)
class PlateState:
    u: np.ndarray
    v: np.ndarray
    a: np.ndarray
    force: np.ndarray
    geometry: Geometry
    iterations: int = 0
    defect: float = 0.0


class Sheet(Interface):
    """One immersed midsurface. A finite rotation can reverse the global normal."""

    def wall(self, u, v):
        x = self.points + vectors(u, len(self.points), "displacement")
        area, normal = self._geometry(x)
        return Wall(self.H @ x, self.H @ vectors(v, len(self.points), "velocity"), area, normal)


class Plate:
    """Pinned square, isotropic plane stress, trapezoidal translational mass."""

    def __init__(self, n, length, thickness, density, young, poisson):
        if (
            type(n) is not int
            or n < 3
            or not np.isfinite([length, thickness, density, young, poisson]).all()
            or min(length, thickness, density, young) <= 0
            or not -1 < poisson < 0.5
        ):
            raise ValueError("invalid plate grid or material")
        self.n = n
        self.length = length
        self.pitch = h = length / n
        self.thickness = thickness
        self.B = young * thickness**3 / (12 * (1 - poisson**2))
        self.E = young
        self.nu = poisson
        self.D = (
            young
            / (1 - poisson**2)
            * np.array([[1, poisson, 0], [poisson, 1, 0], [0, 0, (1 - poisson) / 2]])
        )
        x = np.arange(n + 1) * h
        xs, ys = np.meshgrid(x, x - length / 2, indexing="ij")
        self.points = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
        i = np.arange(xs.size).reshape(xs.shape)
        self.faces = np.column_stack(
            [v.ravel() for v in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:])]
        )
        self.area = np.bincount(self.faces.ravel()) * (h * h / 4)
        self.mass = self.area * (density * thickness)
        self.fixed = xs.ravel() == 0
        self.inv_mass = (~self.fixed / self.mass)[:, None]
        self.A = _kinematics(n, h, self.faces)
        self.AT = self.A.T.tocsr()
        # One directed segment per grid edge. The second array indexes
        # neighbouring segments of each material line, in both directions.
        ids = np.arange(n * (n + 1)).reshape(n, n + 1)
        origin = np.concatenate([i[:-1, :].ravel(), i[:, :-1].T.ravel()])
        dest = np.concatenate([i[1:, :].ravel(), i[:, 1:].T.ravel()])
        rows = np.arange(2 * len(origin) + 1, step=2)
        self.Ediff = sparse.csr_matrix(
            (np.tile([-1.0, 1.0], len(origin)), np.column_stack([origin, dest]).ravel(), rows),
            shape=(len(origin), len(self.points)),
        )
        self.ET = self.Ediff.T.tocsr()
        self.hinge_nodes = np.concatenate([i[1:-1, :].ravel(), i[:, 1:-1].T.ravel()])
        self.hinge_weight = self.B * self.area[self.hinge_nodes] / h**2
        self.left = np.concatenate([ids[:-1].ravel(), ids[:-1].ravel() + ids.size])
        self.right = self.left + n + 1
        self.surface = Sheet(self.points, self.faces)

    def geometry(self, u):
        pos = self.points + vectors(u, len(self.points), "displacements")
        g = self.A @ pos
        m = 8 * len(self.faces)
        edges = g[:m].reshape(2, -1, 3)
        x, y = edges
        tangents = g[m:].reshape(5, -1, 3)
        # Each bilinear cell must have a consistent local orientation.
        # Its area vector is affine in local coordinates, so a positive
        # projection at all four corners suffices throughout that face.
        corners = np.cross(x, y).reshape(-1, 4, 3)
        if np.any(np.einsum("ijk,ik->ij", corners, corners.mean(axis=1)) <= 1e-12):
            raise ValueError("collapsed or folded plate element")
        c = np.cross(tangents[0], tangents[1])
        scale = np.sqrt(_dot(c, c))[:, None]
        if not np.isfinite(scale).all() or np.min(scale) < 1.0e-6:
            raise ValueError("collapsed midsurface tangent plane")
        normal = c / scale
        strain = np.column_stack([0.5 * (_dot(x, x) - 1), 0.5 * (_dot(y, y) - 1), _dot(x, y)])
        b = np.einsum("ijk,jk->ji", tangents[2:], normal)
        segment = self.Ediff @ pos
        length = np.sqrt(_dot(segment, segment))[:, None]
        if not np.isfinite(length).all() or np.min(length) < 1.0e-6 * self.pitch:
            raise ValueError("collapsed plate segment")
        unit = segment / length
        cosine = np.clip(_dot(unit[self.left], unit[self.right]), -1.0, 1.0)
        if np.any(cosine <= -1.0 + 1.0e-10):
            raise ValueError("reversed plate edge")
        return Geometry(
            edges,
            tangents[:2],
            tangents[2:],
            c,
            scale,
            normal,
            strain,
            b,
            segment,
            length,
            unit,
            cosine,
        )

    def turn_energy(self, g):
        """Finite-turn correction, fourth order in each material-line angle.

        In cylindrical bending on equal segments the centred second difference
        measures 2 sin(theta/2). Upgrade its square to 4 tan(theta/2)^2 to
        prevent a folded edge losing all restoring moment as theta reaches pi.
        This adds no linear stiffness and vanishes upon refinement.
        """
        c = g.turn_cosine
        w = self.hinge_weight * (1.0 - c) ** 2 / (1.0 + c)
        return np.bincount(self.hinge_nodes, weights=w, minlength=len(self.points))

    def _turn_gradient(self, s, t):
        # Exact divided difference of (1-c)^2/(1+c) = c - 3 + 4/(1+c).
        z = self.hinge_weight * (1.0 - 4.0 / ((1.0 + s.turn_cosine) * (1.0 + t.turn_cosine)))
        unit = (s.unit_edges + t.unit_edges) * 0.5
        tangents = np.zeros_like(unit)
        tangents[self.left] = z[:, None] * unit[self.right]
        tangents[self.right] += z[:, None] * unit[self.left]
        length = (s.edge_lengths + t.edge_lengths) * 0.5
        v = (s.edge_vectors + t.edge_vectors) * 0.5
        g = (tangents - v * (_dot(unit, tangents)[:, None] / length)) / length
        return self.ET @ g

    def parts(self, g):
        """Per-cell extensional and nodal flexural energy, in joules."""
        membrane = self.thickness * self.pitch**2 / 8 * _dot(g.metric @ self.D, g.metric)
        bending = self.thickness**3 / 24 * self.area * _dot(g.curvature @ self.D, g.curvature)
        return membrane.reshape(-1, 4).sum(axis=1), bending + self.turn_energy(g)

    def potential(self, g):
        a, b = self.parts(g)
        return float(a.sum() + b.sum())

    def gradient(self, s, t=None):
        """Internal nodal force. Its two-state form integrates the work exactly."""
        if t is None:
            t = s
        em = (s.metric + t.metric) @ (self.D * (self.thickness * self.pitch**2 / 8))
        x, y = (s.edges + t.edges) * 0.5
        ex = em[:, 0:1] * x + em[:, 2:3] * y
        ey = em[:, 1:2] * y + em[:, 2:3] * x
        bm = ((s.curvature + t.curvature) @ (self.D * (self.thickness**3 / 24))) * self.area[
            :, None
        ]
        normal = (s.normal + t.normal) * 0.5
        second = bm.T[:, :, None] * normal
        gn = np.einsum("ijk,ji->jk", s.second + t.second, bm) * 0.5
        # delta(normal)=(delta(cross)-normal_bar*delta(scale))/scale_bar.
        # delta(scale)=cross_bar dot delta(cross)/scale_bar.
        scale = (s.scale + t.scale) * 0.5
        c = (s.cross + t.cross) * 0.5
        gc = (gn - c * (_dot(gn, normal)[:, None] / scale)) / scale
        tx, ty = (s.tangent + t.tangent) * 0.5
        gx = np.cross(ty, gc)
        gy = np.cross(gc, tx)
        return self.AT @ np.vstack([ex, ey, gx, gy, second.reshape(-1, 3)]) + self._turn_gradient(
            s, t
        )

    def fields(self, g):
        """Cell averages and two face stresses in reference directions (Pa)."""
        ext, flex = self.parts(g)
        strain = g.metric.reshape(-1, 4, 3).mean(axis=1)
        curvature = g.curvature[self.faces].mean(axis=1)
        z = 0.5 * self.thickness * curvature
        sigma = np.stack([(strain - z) @ self.D, (strain + z) @ self.D], axis=1)
        return dict(
            membrane_strain=strain,
            curvature=curvature,
            stress_Pa=sigma,
            membrane_J=ext,
            turn_correction_J=(self.turn_energy(g) / self.area)[self.faces].sum(axis=1)
            * self.pitch**2
            / 4,
            bending_J=(flex / self.area)[self.faces].sum(axis=1) * self.pitch**2 / 4,
        )


class PlateStep:
    """Implicit average-velocity step with a work-conjugate internal force pair."""

    def __init__(self, plate, dt, *, rtol=2e-10, atol=1e-11, max_iter=40):
        if (
            not np.isfinite([dt, rtol, atol]).all()
            or min(dt, rtol, atol) <= 0
            or type(max_iter) is not int
            or max_iter < 2
        ):
            raise ValueError("invalid plate time step or iteration controls")
        self.solid, self.dt = plate, dt
        self.rtol, self.atol, self.max_iter = rtol, atol, max_iter

    def initial(self, *, force=None, u=None, v=None):
        s = self.solid

        def field(x):
            return (
                np.zeros_like(s.points)
                if x is None
                else vectors(x, len(s.points), "initial").copy()
            )

        u, v, force = map(field, (u, v, force))
        if np.any(u[s.fixed]) or np.any(v[s.fixed]):
            raise ValueError("pinned edge must stay at rest")
        g = s.geometry(u)
        a = s.inv_mass * (force - s.gradient(g))
        return PlateState(u, v, a, force, g)

    def energy(self, state):
        s = self.solid
        return float(s.mass @ _dot(state.v, state.v) * 0.5), s.potential(state.geometry)

    def trial(self, state, force):
        s, dt = self.solid, self.dt
        force = vectors(force, len(s.points), "applied force")
        avg = 0.5 * (force + state.force)
        dv = dt * state.a
        for i in range(1, self.max_iter + 1):
            u = state.u + dt * (state.v + 0.5 * dv)
            g = s.geometry(u)
            change = dt * s.inv_mass * (avg - s.gradient(state.geometry, g))
            res = float(np.max(abs(change - dv)))
            if res <= self.atol + self.rtol * np.max(abs(change)):
                v = state.v + dv
                a = s.inv_mass * (force - s.gradient(g))
                return PlateState(u, v, a, force.copy(), g, i, res)
            dv = change
        raise RuntimeError(
            f"implicit plate solve did not converge, velocity residual {res:.4g} m/s. Reduce dt."
        )
