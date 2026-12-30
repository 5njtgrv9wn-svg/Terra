"""Linear acoustic duct solver for a pair of fluids separated by a 3-D solid.

Pressure at cell centres, axial velocity on faces. Physical cross-section A
and the normal of the solid are reference values. An interface moving along
its outward normal displaces (compresses) the corresponding fluid. The two
ducts may differ in properties, end conditions and initial pressure.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .interface import vectors


def _value(bc, t):
    value = float(bc(t) if callable(bc) else bc)
    if not np.isfinite(value):
        raise ValueError("nonfinite pressure boundary")
    return value


class Duct:
    """Straight z-directed duct, SI inputs. Ends are sealed (None) or
    prescribed gauge pressure in Pa (number or a deterministic function of s).

    Each surface quadrature point is allocated to the axial control volume
    containing its reference z coordinate. Match axial cells to solid faces
    or use a sufficiently fine quadrature on the common interface.

    At nonzero initial solid displacement u0, set d0=surface.H @ u0 (m).
    Initial pressure p0 (Pa) applies at this configuration. The reference
    area, normal and axial cell assignments remain unchanged.
    """

    def __init__(
        self,
        surface,
        *,
        dt,
        length,
        area,
        cells,
        rho,
        speed,
        inlet=None,
        outlet=None,
        drag=0.0,
        p0=0.0,
        w0=0.0,
        z0=0.0,
        d0=None,
    ):
        lengths = [dt, length, area, rho, speed]
        if not np.isfinite(lengths).all() or min(lengths) <= 0:
            raise ValueError("invalid fluid dimensions or properties")
        if type(cells) is not int or cells < 1 or not 0 <= drag < np.inf:
            raise ValueError("invalid cell count or drag")
        self.surface, self.step, self.dt = surface, 0, dt
        self.ends = (inlet, outlet)
        self.cells = n = cells
        self.dz, self.area, self.drag = length / n, area, drag
        self.rho, self.bulk = rho, rho * speed**2
        self._candidate = None
        z = (surface.reference[:, 2] - z0) / self.dz
        if (
            not np.isfinite(z).all()
            or np.any(z < 0)
            or np.any(z >= n)
            or len(np.unique(z.astype(int))) != n
        ):
            raise ValueError("wall quadrature must cover every duct cell and stay inside")
        self.index = z.astype(int)
        self.da = surface.area[:, None] * surface.normal
        self._swept = np.zeros(n) if d0 is None else self._sweep(d0)
        # Work-conjugate discrete divergence and negative gradient.
        D = area * sparse.diags((-np.ones(n), np.ones(n)), (0, 1), shape=(n, n + 1))
        active = np.ones(n + 1, dtype=bool)
        active[0], active[-1] = inlet is not None, outlet is not None
        self.active = active
        D = D.tocsr()[:, active]
        mf = np.full(n + 1, rho * area * self.dz)
        mf[[0, -1]] *= 0.5
        self._mf = mf[active]
        self._storage = np.r_[np.full(n, area * self.dz / self.bulk), self._mf]
        M = sparse.diags(self._storage)
        L = sparse.bmat([[None, -D], [D.T, -sparse.diags(drag * self._mf)]], format="csc")
        self._factor = splu((M - dt / 2 * L).tocsc())
        self._rhs = (M + dt / 2 * L).tocsr()
        w = np.broadcast_to(np.asarray(w0, dtype=float), (n + 1,))
        self._x = np.r_[np.broadcast_to(np.asarray(p0, dtype=float), (n,)), w[active]]
        if not np.isfinite(self._x).all() or np.any(w[~active] != 0):
            raise ValueError("invalid initial state or velocity at a sealed end")
        self.balance = {}

    def _sweep(self, displacement):
        d = vectors(displacement, self.surface.count, "wall displacement")
        swept = np.bincount(self.index, np.sum(d * self.da, axis=1), minlength=self.cells)
        if not np.isfinite(swept).all() or np.any(np.abs(swept) >= self.dz * self.area):
            raise ValueError("wall displacement outside linear duct model")
        return swept

    @property
    def pressure(self):
        return self._x[: self.cells].copy()

    @property
    def velocity(self):
        w = np.zeros(self.cells + 1)
        w[self.active] = self._x[self.cells :]
        return w

    @property
    def volume_change(self):
        """Linearized fluid volume change per cell, in cubic metres."""
        return -self._swept.copy()

    def energy(self):
        return float(0.5 * np.sum(self._storage * self._x**2))

    def forces(self):
        return -self._x[self.index, None] * self.da

    def trial(self, positions, velocities, areas):
        """Work with reference areas throughout the linearized equations."""
        self._candidate = None
        d = vectors(positions, self.surface.count, "wall position") - self.surface.reference
        return self.trial_displacement(d, velocities, areas)

    def trial_displacement(self, displacement, velocities, areas):
        """Use the small increment directly to avoid subtracting large coordinates."""
        self._candidate = None
        n, dt = self.cells, self.dt
        swept = self._sweep(displacement)
        ds = swept - self._swept
        b = np.zeros(n + 1)
        for end, sign in [(0, 1), (-1, -1)]:
            bc = self.ends[end]
            if bc is not None:
                b[end] = (
                    sign
                    * self.area
                    * 0.5
                    * (_value(bc, self.step * dt) + _value(bc, (self.step + 1) * dt))
                )
        rhs = self._rhs @ self._x
        rhs[:n] += ds
        rhs[n:] += dt * b[self.active]
        y = self._factor.solve(rhs)
        if not np.isfinite(y).all():
            raise FloatingPointError("nonfinite acoustic state")
        mid = (y + self._x) * 0.5
        change = float(0.5 * np.dot(self._storage, y * y - self._x * self._x))
        drive = float(dt * np.dot(mid[n:], b[self.active]))
        wall = float(np.dot(ds, mid[:n]))
        loss = float(dt * self.drag * np.dot(self._mf, mid[n:] ** 2))
        balance = dict(
            change_J=change,
            ends_J=drive,
            wall_J=wall,
            drag_J=loss,
            defect_J=change - drive - wall + loss,
        )
        self._candidate = y, swept, balance
        return -y[self.index, None] * self.da

    def commit(self):
        if self._candidate is None:
            raise RuntimeError("no candidate duct state")
        self._x, self._swept, self.balance = self._candidate
        self.step += 1
        self._candidate = None

    def rollback(self):
        self._candidate = None
