"""Planar finite-rotation Ritz dynamics with a closed three-dimensional wetted skin."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import eigvalsh

from .interface import vectors
from .mesh import block

# A dimensional realization of Tian et al. (2014), §4.6. Width sets Re.
WIDTH = 0.01
LENGTH = 5 * WIDTH
THICKNESS = 0.2 * WIDTH
SPEED = 0.16
RHO = 1000.0
DENSITY = 0.678 * RHO
YOUNG = 19054.9 * RHO * SPEED**2
POISSON = 0.4
VOLUME = WIDTH * LENGTH * THICKNESS
MASS = VOLUME * DENSITY
SECOND_MOMENT = WIDTH * THICKNESS**3 / 12
REFERENCE_FORCE = 0.5 * RHO * SPEED**2 * WIDTH * LENGTH
BUOYANCY = 0.2465 * RHO * SPEED**2 * WIDTH * LENGTH


def _basis(x, n):
    """Return orthonormal shifted Legendre polynomials and their integrals from zero."""
    p = legvander(2 * x - 1, n)
    scale = np.sqrt(2 * np.arange(n) + 1)
    integ = np.empty((len(x), n))
    integ[:, 0] = x
    integ[:, 1:] = (p[:, 2:] - p[:, :-2]) / (2 * scale[1:])
    return p[:, :-1] * scale, integ


@dataclass(frozen=True)
class BladeState:
    u: np.ndarray
    v: np.ndarray
    a: np.ndarray
    q: np.ndarray
    rate: np.ndarray
    alpha: np.ndarray
    iterations: int = 0
    residual_Nm: float = 0.0


class BladeDynamics:
    """Inextensible Kirchhoff beam, positive rotation from +z towards +x.

    The angle field has a built-in clamp. Sections are rigid. The nodal wall
    forces have all three components, but projections use only components
    doing work on the admissible deformation. Axial forces contribute on
    the deflected beam. There is no torsional or side-bending degree of freedom.
    """

    def __init__(self, dt, *, order=6, segments=40, bending="beam"):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("expected a positive dt")
        if type(order) is not int or not 2 <= order <= 16:
            raise ValueError("angle order must be an integer from 2 to 16")
        if type(segments) is not int or not 2 * order <= segments <= 4096 or segments % 2:
            raise ValueError("need an even number of segments from 2*order to 4096")
        if bending not in ("beam", "plate"):
            raise ValueError("choose beam or plate bending")
        self.dt = float(dt)
        self.order = order
        self.segments = segments
        # The four corner lines define a surface interpolation mesh. There
        # are no Hex8 constitutive evaluations in this model.
        size = (THICKNESS, WIDTH, LENGTH)
        self.solid = block(size, (1, 1, segments), origin=-0.5 * np.array(size))
        self.station = np.linspace(0.0, 1.0, segments + 1)
        self._x = self.solid.points[:, 0].reshape(4, -1)[:, :1]
        self._psi, self._B = _basis(self.station, order)

        # Project the tangent onto the Legendre interpolant at Gauss sites.
        # Integrate the interpolant to each mass point and wall section.
        x, w = leggauss(max(24, 4 * order))
        x, w = 0.5 * (x + 1), 0.5 * w
        psi, primitive = _basis(x, len(x))
        self._A = primitive[:, :order]
        self._center = LENGTH * primitive @ (psi.T * w)
        self._wall = LENGTH * _basis(self.station, len(x))[1] @ (psi.T * w)
        self._integrated_mass = self._center.T @ ((MASS * w)[:, None] * self._center)
        self._rotary = DENSITY * SECOND_MOMENT * LENGTH * self._A.T @ (w[:, None] * self._A)
        self.EI = YOUNG * SECOND_MOMENT
        if bending == "plate":
            self.EI /= 1.0 - POISSON**2
        self._K = np.eye(order) * (self.EI / LENGTH)
        self._M0 = self._A.T @ self._integrated_mass @ self._A + self._rotary
        self.frequencies_Hz = np.sqrt(eigvalsh(self._K, self._M0)) / (2 * np.pi)
        self._zero = np.zeros(order)

    def _vector(self, x):
        y = np.asarray(x, dtype=float)
        if y.shape != (self.order,) or not np.all(np.isfinite(y)):
            raise ValueError("invalid angle coordinates")
        return y

    def body_force(self, buoyant):
        """Consistent net buoyancy along +z. Use composite Simpson weights."""
        f = np.zeros_like(self.solid.points)
        if buoyant:
            line = f[:, 2].reshape(4, -1)
            line[:] = 2
            line[:, ::2] = 1
            line[:, [0, -1]] = 0.5
            line *= BUOYANCY / (6 * self.segments)
        return f

    def _section_load(self, force):
        f = vectors(force, len(self.solid.points), "blade force").reshape(4, -1, 3)
        fx, fz = f[:, :, 0], f[:, :, 2]
        return (
            self._wall.T @ fx.sum(axis=0),
            self._wall.T @ fz.sum(axis=0),
            (self._x * fx).sum(axis=0),
            (self._x * fz).sum(axis=0),
        )

    def _balance(self, q, v, a, load, dq, dv, da):
        """D'Alembert residual and exact tangent for increments (dq,dv,da)*delta."""
        A, B, M = self._A, self._B, self._integrated_mass
        theta, omega, alpha = A @ q, A @ v, A @ a
        s, c = np.sin(theta), np.cos(theta)
        edges = B @ q
        sb, cb = np.sin(edges), np.cos(edges)
        fx, fz, mx, mz = load
        # Integrated centreline inertia minus external loads. The offset
        # couples mx,mz still depend on the actual section orientation.
        px = M @ (c * alpha - s * omega**2) - fx
        pz = M @ (-s * alpha - c * omega**2) - fz
        residual = (
            self._K @ q + self._rotary @ a + A.T @ (c * px - s * pz) + B.T @ (sb * mx + cb * mz)
        )
        normal = da - dq * omega**2
        tangent = dq * alpha + 2 * dv * omega
        dpx = M @ ((c * normal - s * tangent)[:, None] * A)
        dpz = M @ ((-s * normal - c * tangent)[:, None] * A)
        jacobian = (
            dq * self._K
            + da * self._rotary
            + A.T @ (c[:, None] * dpx - s[:, None] * dpz - (dq * (s * px + c * pz))[:, None] * A)
            + B.T @ ((dq * (cb * mx - sb * mz))[:, None] * B)
        )
        return residual, jacobian

    def generalized(self, q, force):
        """Generalized moments in N m, conjugate to the angle coordinates."""
        q = self._vector(q)
        fx, fz, mx, mz = self._section_load(force)
        a, b = self._A @ q, self._B @ q
        return self._A.T @ (np.cos(a) * fx - np.sin(a) * fz) - self._B.T @ (
            np.sin(b) * mx + np.cos(b) * mz
        )

    def _state(self, q, v, a, iterations=0, residual=0.0):
        """Reconstruct displacement, velocity and acceleration including centripetal terms."""
        A, B, W = self._A, self._B, self._wall
        theta, omega, alpha = A @ q, A @ v, A @ a
        angle, speed, accel = B @ q, B @ v, B @ a
        s, c = np.sin(theta), np.cos(theta)
        sb, cb = np.sin(angle), np.cos(angle)
        x = self._x
        u, du, ddu = (np.zeros((4, len(angle), 3)) for _ in range(3))
        u[:, :, 0] = W @ s + x * (cb - 1)
        u[:, :, 2] = W @ (c - 1) - x * sb
        du[:, :, 0] = W @ (c * omega) - x * sb * speed
        du[:, :, 2] = W @ (-s * omega) - x * cb * speed
        ddu[:, :, 0] = W @ (c * alpha - s * omega**2) - x * (sb * accel + cb * speed**2)
        ddu[:, :, 2] = W @ (-s * alpha - c * omega**2) - x * (cb * accel - sb * speed**2)
        return BladeState(
            u.reshape(-1, 3),
            du.reshape(-1, 3),
            ddu.reshape(-1, 3),
            q,
            v,
            a,
            iterations,
            residual,
        )

    def kinematics(self, q, rate, alpha):
        return self._state(*[self._vector(x).copy() for x in (q, rate, alpha)])

    def energy(self, state):
        """Return total kinetic energy, including section rotation, and strain energy in J."""
        a = self._A @ state.q
        w = self._A @ state.rate
        p, r = np.cos(a) * w, np.sin(a) * w
        M = self._integrated_mass
        kinetic = p @ M @ p + r @ M @ r + state.rate @ self._rotary @ state.rate
        return float(0.5 * kinetic), float(0.5 * state.q @ self._K @ state.q)

    def root_moment(self, q):
        return float(self.EI / LENGTH * (self._psi[0] @ q))

    def fields(self, q):
        """Signed curvature at the stations and bending energy integrated over each segment."""
        q = self._vector(q)
        x, w = leggauss(self.order)
        xi = self.station[:-1, None] + (x + 1) / (2 * self.segments)
        curvature = (_basis(xi.ravel(), self.order)[0] @ q).reshape(xi.shape) / LENGTH
        energy = (self.EI * LENGTH / (4 * self.segments)) * (curvature**2 @ w)
        return (self._psi @ q) / LENGTH, energy

    def _solve(self, force, q0, v0, dq, dv, da, guess):
        load = self._section_load(force)
        x = guess
        # Accelerations (dynamic) or rotations (static) are the Newton unknowns.
        for i in range(16):
            q, v, a = q0 + dq * x, v0 + dv * x, da * x
            r, J = self._balance(q, v, a, load, dq, dv, da)
            norm = float(np.max(np.abs(r)))
            if norm <= 1.0e-14 + 1.0e-11 * np.max(np.abs(self._K @ q)):
                return self._state(q, v, a, i, norm)
            x = x - np.linalg.solve(J, r)
        raise RuntimeError("blade equilibrium failed to converge after 16 Newton evaluations")

    def equilibrium(self, force, guess=None):
        """Static solution for a fixed nodal load in the spatial frame."""
        z = self._zero
        return self._solve(force, z, z, 1.0, 0.0, 0.0, z if guess is None else self._vector(guess))

    def initial(self, force=None, q=None, rate=None):
        """Initial acceleration from the instantaneous force balance."""
        f = np.zeros_like(self.solid.points) if force is None else force
        z = self._zero
        return self._solve(
            f,
            z if q is None else self._vector(q),
            z if rate is None else self._vector(rate),
            0.0,
            0.0,
            1.0,
            z,
        )

    def trial(self, state, force):
        """One average-acceleration Newmark trial, with prescribed endpoint forces."""
        h = 0.5 * self.dt
        v0 = state.rate + h * state.alpha
        q0 = state.q + h * (state.rate + v0)
        return self._solve(force, q0, v0, h**2, h, 1.0, state.alpha)
