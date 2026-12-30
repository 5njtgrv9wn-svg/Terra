"""Virtual work of a thin cantilever on a translating support.

The span points down the hanging plate (+y). Positive plunge is cross-flow
(+z). The root translation is prescribed in the lab frame. Only the elastic
part of displacement is projected onto the inclined plate normal.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Optional

import numpy as np
from numpy.polynomial.legendre import legder, leggauss, legint, legval
from scipy.linalg import eigh

from .interface import Interface, vectors


@dataclass(frozen=True)
class Specimen:
    """Short PTFE wing. The grip and spring are optional fixture sensitivities."""

    chord_m: float = 0.100
    span_m: float = 0.150
    thickness_m: float = 0.001
    density_kg_m3: float = 2200.0
    young_Pa: float = 0.80e9
    poisson: float = 0.46
    angle_deg: float = 15.0
    gravity_m_s2: float = 9.80665
    grip_m: float = 0.0
    root_spring_Nm_rad: Optional[float] = None

    def __post_init__(self):
        spring = self.root_spring_Nm_rad
        if not (
            all(
                0 < x < np.inf
                for x in (
                    self.chord_m,
                    self.span_m,
                    self.thickness_m,
                    self.density_kg_m3,
                    self.young_Pa,
                )
            )
            and -1 < self.poisson < 0.5
            and -90 < self.angle_deg < 90
            and 0 <= self.gravity_m_s2 < np.inf
            and 0 <= self.grip_m < self.span_m
            and (spring is None or 0 < spring < np.inf)
        ):
            raise ValueError("invalid plate material, orientation, span or support")

    @property
    def free_m(self):
        return self.span_m - self.grip_m

    @property
    def mass_kg(self):
        return self.chord_m * self.span_m * self.thickness_m * self.density_kg_m3

    @property
    def EI_Nm2(self):
        return self.young_Pa * self.chord_m * self.thickness_m**3 / 12

    @property
    def rigidity_Nm(self):
        return self.EI_Nm2 / (self.chord_m * (1 - self.poisson**2))

    @property
    def normal(self):
        a = np.deg2rad(self.angle_deg)
        return np.array([np.sin(a), 0.0, np.cos(a)])

    def tension(self, y, rho):
        """Positive tensile resultant per unit chord from submerged weight."""
        return (self.density_kg_m3 - rho) * self.thickness_m * self.gravity_m_s2 * (self.span_m - y)


def _axis(x, n, order):
    """Normalized shifted Legendre polynomials differentiated in [0,1]."""
    c = np.diag(np.sqrt(2 * np.arange(n) + 1.0))
    if order < 0:
        c = legint(c, m=-order, lbnd=-1.0, scl=0.5)
    elif order:
        c = legder(c, m=order, scl=2.0)
    return legval(2 * x - 1, c).T


def _gauss(n):
    x, w = leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


def _grid(x, y):
    return np.repeat(x, len(y)), np.tile(y, len(x))


class Ritz:
    """Kirchhoff–Love plate with a free perimeter except the driven root.

    Each trial function is a chord polynomial times a twice-integrated span
    polynomial. A rotational spring enables extra linear-in-span functions.
    """

    def __init__(self, plate, order=(5, 8), rho=1000.0):
        if (
            len(order) != 2
            or not all(type(k) is int and 1 <= k <= 16 for k in order)
            or not 0 <= rho < np.inf
        ):
            raise ValueError("invalid Ritz orders or displaced fluid density")
        self.p, self.rho = plate, rho
        p = self.p
        self.order = nx, ny = tuple(order)
        self.size = nx * (ny + int(p.root_spring_Nm_rad is not None))
        ax, wx = _gauss(nx + 1)
        ay, wy = _gauss(ny + 3)
        x, y = _grid(ax * p.chord_m, p.grip_m + ay * p.free_m)
        w = np.outer(wx, wy).ravel() * p.chord_m * p.free_m
        B = self.basis(x, y)
        X, Y = self.basis(x, y, 1, 0), self.basis(x, y, 0, 1)
        XX, YY, XY = self.basis(x, y, 2, 0), self.basis(x, y, 0, 2), self.basis(x, y, 1, 1)

        def gram(a, b, weight=w):
            return a.T @ (weight[:, None] * b)

        mu = p.thickness_m * p.density_kg_m3
        self.mass = mu * (gram(B, B) + p.thickness_m**2 / 12 * (gram(X, X) + gram(Y, Y)))
        self.base_mass = mu * p.normal[2] * (w @ B)
        self.bending = p.rigidity_Nm * (
            gram(XX, XX)
            + gram(YY, YY)
            + p.poisson * (gram(XX, YY) + gram(YY, XX))
            + 2 * (1 - p.poisson) * gram(XY, XY)
        )
        self.geometric = gram(Y, Y, w * p.tension(y, rho))
        self.support = np.zeros_like(self.mass)
        if p.root_spring_Nm_rad is not None:
            slope = self.basis(ax * p.chord_m, np.full_like(ax, p.grip_m), 0, 1)
            self.support = p.root_spring_Nm_rad * gram(slope, slope, wx)
        self.stiffness = self.bending + self.geometric + self.support
        self.omega2, self.vectors = eigh(self.stiffness, self.mass)
        if self.omega2.min() <= 0:
            raise ValueError("unsupported or unstable prestressed plate")
        self.Hz = np.sqrt(self.omega2) / (2 * np.pi)

    def basis(self, x, y, dx=0, dy=0):
        """Rows at paired dimensional coordinates, measured from nose and root."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 1 or y.shape != x.shape or min(dx, dy) < 0 or max(dx, dy) > 2:
            raise ValueError("supply paired in-plane coordinates and derivatives up to order two")
        p = self.p
        t = np.maximum(y - p.grip_m, 0) / p.free_m
        chord = _axis(x / p.chord_m, self.order[0], dx) / p.chord_m**dx
        span = _axis(t, self.order[1], dy - 2)
        if p.root_spring_Nm_rad is not None:
            span = np.column_stack((span, (t, np.ones_like(t), np.zeros_like(t))[dy]))
        span[y < p.grip_m] = 0
        return (chord[:, :, None] * span[:, None, :]).reshape(len(x), self.size) / p.free_m**dy

    def shapes(self, x, y, modes, dx=0, dy=0):
        return self.basis(x, y, dx, dy) @ self.vectors[:, :modes]

    def cell_stiffness(self, nx, ny, modes):
        """Integrate each cell by Gaussian quadrature, including a possible grip."""
        p = self.p
        dx, dy = p.chord_m / nx, p.span_m / ny
        x0, y0 = _grid(np.arange(nx) * dx, np.arange(ny) * dy)
        length = np.clip(y0 + dy - p.grip_m, 0, dy)
        lo = np.maximum(y0, p.grip_m)
        ax, wx = _gauss(self.order[0])
        ay, wy = _gauss(self.order[1] + 2)
        out = np.zeros((len(x0), modes, modes))
        # Assemble on the fine wall only when a snapshot needs local energies.
        for a, wa in zip(ax, wx):
            for b, wb in zip(ay, wy):
                x, y = x0 + a * dx, lo + b * length
                xx, yy, xy, sy = [
                    self.shapes(x, y, modes, i, j) for i, j in [(2, 0), (0, 2), (1, 1), (0, 1)]
                ]

                def outer(left, right):
                    return left[:, :, None] * right[:, None, :]

                out += (wa * wb * dx * length)[:, None, None] * (
                    p.rigidity_Nm
                    * (
                        outer(xx, xx)
                        + outer(yy, yy)
                        + p.poisson * (outer(xx, yy) + outer(yy, xx))
                        + 2 * (1 - p.poisson) * outer(xy, xy)
                    )
                    + p.tension(y, self.rho)[:, None, None] * outer(sy, sy)
                )
            if p.root_spring_Nm_rad is not None:
                ids = np.arange(nx) * ny + min(int(p.grip_m / dy), ny - 1)
                slope = self.shapes(x0[ids] + a * dx, np.full(nx, p.grip_m), modes, 0, 1)
                out[ids] += wa * p.root_spring_Nm_rad / nx * slope[:, :, None] * slope[:, None, :]
        return out


@dataclass(frozen=True)
class Point:
    z: float
    v: float
    a: float


@dataclass(frozen=True)
class Motion:
    """Quintic blend from rest to a held displacement or a steady cosine."""

    amplitude_m: float
    rise_s: float
    frequency_Hz: float = 0.0

    def __post_init__(self):
        if not (
            0 < self.amplitude_m < np.inf
            and 0 < self.rise_s < np.inf
            and 0 <= self.frequency_Hz < np.inf
        ):
            raise ValueError("invalid plunge amplitude, rise or frequency")

    def __call__(self, t):
        x = min(1.0, max(t / self.rise_s, 0.0))
        s = x**3 * (10 + x * (-15 + 6 * x))
        v = 30 * x**2 * (1 - x) ** 2 / self.rise_s
        a = 60 * x * (1 - x) * (1 - 2 * x) / self.rise_s**2
        w = 2 * np.pi * self.frequency_Hz
        c = self.amplitude_m * np.cos(w * t)
        d = -self.amplitude_m * np.sin(w * t)
        return Point(c * s, c * v + w * d * s, c * (a - w * w * s) + 2 * w * d * v)


@dataclass(frozen=True)
class State:
    step: int
    base: Point
    q: np.ndarray
    rate: np.ndarray
    alpha: np.ndarray
    u: np.ndarray
    v: np.ndarray
    a: np.ndarray
    force: np.ndarray
    root_N: float


class PlungeDynamics:
    """Mass-normalized transverse modes and a prescribed absolute root translation."""

    def __init__(self, plate, dt, motion, *, cells=(16, 24), modes=8, rigid=False, damping=0.0):
        if (
            len(cells) != 2
            or not all(type(k) is int and k >= 2 for k in cells)
            or not 0 < dt < np.inf
            or type(modes) is not int
            or not 0 <= modes <= plate.size
            or not 0 <= damping < 1
            or type(rigid) is not bool
        ):
            raise ValueError("invalid wall, time step, modal count, or damping")
        self.solid = self
        self.plate = plate
        self.dt, self.motion = dt, motion
        self.count = 0 if rigid else (modes or plate.size)
        self.k = plate.omega2[: self.count]
        self.d = 2 * damping * np.sqrt(self.k)
        self.cross = plate.base_mass @ plate.vectors[:, : self.count]
        self.mass = plate.p.mass_kg
        p = plate.p
        nx, ny = self.cells = tuple(cells)
        i = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
        self.faces = np.stack((i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]), axis=2).reshape(
            -1, 4
        )
        self.x, self.y = _grid(np.linspace(0, p.chord_m, nx + 1), np.linspace(0, p.span_m, ny + 1))
        self.normal = p.normal
        self.points = np.column_stack(
            (self.x * self.normal[2], self.y, (0.5 * p.chord_m - self.x) * self.normal[0])
        )
        self.surface = Interface(self.points, self.faces)
        self.phi = plate.shapes(self.x, self.y, self.count)
        self.slope_x = plate.shapes(self.x, self.y, self.count, 1, 0)
        self.slope_y = plate.shapes(self.x, self.y, self.count, 0, 1)

    def _state(self, i, q, v, a, f, base):
        def field(which, h):
            result = (self.phi @ which)[:, None] * self.normal
            result[:, 2] += h
            return result

        reaction = self.mass * base.a + self.cross @ a - f[:, 2].sum()
        return State(
            i, base, q, v, a, field(q, base.z), field(v, base.v), field(a, base.a), f, reaction
        )

    def initial(self, force=None, q=None, rate=None):
        """Initial accelerations from the same balance as the endpoint trials."""
        z = np.zeros(self.count)
        q = z if q is None else np.asarray(q, dtype=float)
        rate = z if rate is None else np.asarray(rate, dtype=float)
        if q.shape != z.shape or rate.shape != z.shape or not np.isfinite((q, rate)).all():
            raise ValueError("invalid initial mode data")
        f = (
            np.zeros_like(self.points)
            if force is None
            else vectors(force, len(self.points), "load")
        )
        base = self.motion(0)
        a = self.generalized(f) - self.cross * base.a - self.k * q - self.d * rate
        return self._state(0, q, rate, a, f, base)

    def generalized(self, f):
        return self.phi.T @ (f @ self.normal)

    def trial(self, old, force):
        """Average-acceleration Newmark solve at t_{n+1} with fixed t_n."""
        f = vectors(force, len(self.points), "water load")
        h = self.dt / 2
        i = old.step + 1
        base = self.motion(i * self.dt)
        v = old.rate + h * old.alpha
        q = old.q + h * (old.rate + v)
        a = (self.generalized(f) - self.cross * base.a - self.k * q - self.d * v) / (
            1 + h * (self.d + h * self.k)
        )
        return self._state(i, q + h * h * a, v + h * a, a, f, base)

    def energy(self, state):
        v, h = state.rate, state.base.v
        ke = 0.5 * (v @ v + 2 * h * (self.cross @ v) + self.mass * h * h)
        pe = 0.5 * (state.q * self.k) @ state.q
        return float(ke), float(pe)

    @cached_property
    def cell_stiffness(self):
        return self.plate.cell_stiffness(*self.cells, self.count)

    def elastic_by_cell(self, state):
        return 0.5 * np.einsum("i,eij,j->e", state.q, self.cell_stiffness, state.q)

    def balance(self, old, new):
        """Separate prescribed-trajectory quadrature error from equilibrium error."""
        dt, a, b = self.dt, old.base, new.base
        hv, ha, v = (a.v + b.v) / 2, (a.a + b.a) / 2, (old.rate + new.rate) / 2
        root = (old.root_N + new.root_N) / 2
        fluid = 0.5 * (old.force + new.force)
        # Only the analytic base deviates from Newmark's trapezoidal kinematics.
        defect = (b.v - a.v - dt * ha) * (self.mass * hv + self.cross @ v) - (
            b.z - a.z - dt * hv
        ) * (root + fluid[:, 2].sum())
        return dict(
            work_J=float(np.sum(fluid * (new.u - old.u))),
            root_work_J=float(root * (b.z - a.z)),
            loss_J=float(dt * (self.d * v) @ v),
            base_quadrature_J=float(defect),
        )
