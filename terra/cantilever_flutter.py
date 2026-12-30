"""Uniform Euler–Bernoulli/Saint-Venant cantilever for finite-wing UVLM.

SI. Downward flexure is positive and pitch positive nose-up. The mass axis
lies offset metres aft of the elastic axis. Radius is about the mass axis.
All dry and aerodynamic basis functions use the *same* coordinate signs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize

from .flutter import Strips, cantilever_shapes
from .vortex import FiniteWing, Planform


@dataclass(frozen=True)
class Beam:
    span: float
    chord: float
    axis: float
    offset: float
    radius: float
    line_mass: float
    EI: float
    GJ: float
    compression_g: float = 0.0

    def __post_init__(self):
        if (
            not all(
                0 < a < np.inf
                for a in (self.span, self.chord, self.radius, self.line_mass, self.EI, self.GJ)
            )
            or not 0 <= self.axis <= self.chord
            or not 0 <= self.axis + self.offset <= self.chord
            or not np.isfinite(self.compression_g)
        ):
            raise ValueError("expected positive SI dimensions and axes inside chord")

    @classmethod
    def from_station(cls, *, station, bending, torsion, **kwargs):
        """Infer prismatic rigidities from a spar force and a torque applied at y.

        bending = F*y / (w/y) and torsion = T/theta, in N m per radian.
        The static readings may already include root/support compliance.
        """
        if not 0 < station <= kwargs["span"]:
            raise ValueError("load station outside beam")
        return cls(EI=bending * station / 3, GJ=torsion * station, **kwargs)

    def strips(self, count=4, rho=1.225, damping=0.0):
        """Galerkin discretization, count shapes per family, constant modal damping."""
        if type(count) is not int or not 1 <= count <= 6 or not 0 <= damping < 1:
            raise ValueError("use 1..6 modes per family and a damping ratio in [0, 1)")
        length, b = self.span, self.chord / 2
        t, w = np.polynomial.legendre.leggauss(64)
        y, weights = 0.5 * (t + 1), 0.5 * w * length
        h, p, d2, d1 = cantilever_shapes(y, count, length)

        def gram(a):
            v = a * np.sqrt(weights[:, None])
            return v.T @ v

        mass = self.line_mass * (gram(b * h + self.offset * p) + self.radius**2 * gram(p))
        kb = self.EI * gram(b * d2)
        if self.compression_g:
            # Slope at y from the clamped-root condition and the curvatures.
            u, v = np.polynomial.legendre.leggauss(24)
            bins = y[:, None] * (u + 1) / 2
            curvature = cantilever_shapes(bins.ravel(), count, length)[2]
            slope = np.einsum("ijk,j,i->ik", curvature.reshape(len(y), -1, count), v, y)
            slope *= b * length / 2
            compression = self.line_mass * self.compression_g * length
            kb -= compression * gram(slope * np.sqrt(1 - y[:, None]))
        stiff = linalg.block_diag(kb, self.GJ * gram(d1))
        damp = None
        if damping:
            eig, modes = linalg.eigh(stiff, mass)
            if eig.min() <= 0:
                raise ValueError("beam unstable under axial load")
            psi = mass @ modes
            damp = (psi * (2 * damping * np.sqrt(eig))) @ psi.T
        return Strips(
            b=b, a=self.axis / b - 1, rho=rho, M=mass, K=stiff, H=h, P=p, weights=weights, C=damp
        )

    def wing(self, *, m, n, wake_chords, mirror=False, count=4, rho=1.225, damping=0.0):
        strips = self.strips(count, rho, damping)
        grid = Planform(self.chord, self.span, m, n, wake_chords, mirror)
        z = np.r_[grid.y / self.span, np.linspace(0, 1, n + 1)]
        h, p = cantilever_shapes(z, count, self.span)[:2]
        wing = FiniteWing(grid, strips, h[:n], p[:n], h[-1], p[-1])
        wing.node_modes = h[n:], p[n:]
        return wing


def hermite(beam, cells=60):
    """Independent dry FE assembly for w, w' and theta at each node except the clamp.

    Cubic Hermite flexure and linear torsion, consistent section mass with
    inertia coupling. Retains the axial-force term for the gravity check.
    """
    if type(cells) is not int or cells < 1:
        raise ValueError("positive integer cell count required")
    x, w = np.polynomial.legendre.leggauss(4)
    dx = beam.span / cells
    x, w = 0.5 * (x + 1), 0.5 * w * dx
    z = np.zeros_like(x)
    h = np.column_stack(
        (
            1 - 3 * x * x + 2 * x**3,
            dx * x * (1 - x) ** 2,
            z,
            x * x * (3 - 2 * x),
            dx * x * x * (x - 1),
            z,
        )
    )
    p = np.column_stack((z, z, 1 - x, z, z, x))
    d1 = np.column_stack(
        (6 * x * (x - 1) / dx, (3 * x - 1) * (x - 1), z, 6 * x * (1 - x) / dx, x * (3 * x - 2), z)
    )
    d2 = np.column_stack((12 * x - 6, dx * (6 * x - 4), z, 6 - 12 * x, dx * (6 * x - 2), z)) / dx**2
    theta = np.array([0, 0, -1, 0, 0, 1]) / dx

    def gram(a, weights=w):
        return a.T @ (weights[:, None] * a)

    m = beam.line_mass * (gram(h + beam.offset * p) + beam.radius**2 * gram(p))
    k = beam.EI * gram(d2) + beam.GJ * dx * np.outer(theta, theta)
    mass = np.zeros((3 * (cells + 1),) * 2)
    stiff = np.zeros_like(mass)
    for i in range(cells):
        q = slice(3 * i, 3 * i + 6)
        mass[q, q] += m
        force = beam.line_mass * beam.compression_g * (beam.span - dx * (i + x))
        stiff[q, q] += k - gram(d1, w * force)
    return mass[3:, 3:], stiff[3:, 3:]


def neutral_scan(wing, k, *, max_speed=np.inf):
    """Find oscillatory candidates without speed or experimental frequency guesses.

    For zero damping at fixed reduced frequency, D = K + U² F(k). Track the
    complex eigenvalues of -F v = beta K v, where real positive beta = 1/U²
    at neutrality. Polish each imaginary sign change as a root of the actual
    discrete system. This is a finite scan; close crossings can be missed.
    """
    if np.any(wing.C):
        raise ValueError("quadratic-speed scan requires zero structural damping")
    k = np.asarray(k, dtype=float)
    if (
        k.ndim != 1
        or k.size < 2
        or not np.all(np.diff(k) > 0)
        or not (0 < k[0] and k[-1] < np.pi * wing.grid.m / 2)
        or not max_speed > 0
    ):
        raise ValueError("use increasing positive reduced frequencies below step Nyquist")

    # Evaluate the inertial and aerodynamic terms directly at U=1. Avoid
    # subtracting a large, stiff high-mode restoring force at very small k.
    def betas(x):
        s = 1j * x / wing.b
        d = 2 * np.tanh(s * wing.grid.dx / 2) / wing.grid.dx
        return linalg.eigvals(wing.aero(1.0, s) - d**2 * wing.M, wing.K)

    roots = []
    prev = betas(k[0])
    for left, right in zip(k[:-1], k[1:]):
        new = betas(right)
        cost = abs(prev[:, None] - new) / np.maximum(
            abs(prev[:, None]) + abs(new), np.finfo(float).tiny
        )
        cur = new[optimize.linear_sum_assignment(cost)[1]]
        for a, b in zip(prev, cur):
            if a.imag * b.imag > 0 or b.imag == a.imag:
                continue
            weight = a.imag / (a.imag - b.imag)
            beta = a.real + weight * (b.real - a.real)
            if beta <= 0:
                continue
            speed = 1 / np.sqrt(beta)
            omega = (left + weight * (right - left)) * speed / wing.b
            p = wing.neutral(speed, omega)
            if p.speed_m_s > max_speed:
                continue
            if not left - 1e-7 <= p.reduced_frequency <= right + 1e-7:
                raise ArithmeticError("neutral root outside tracked frequency interval")
            if not any(
                np.allclose(
                    (p.speed_m_s, p.omega_rad_s),
                    (q.speed_m_s, q.omega_rad_s),
                    rtol=1e-7,
                    atol=1e-10,
                )
                for q in roots
            ):
                roots.append(p)
        prev = cur
    return sorted(roots, key=lambda p: p.speed_m_s)


def neutral_mode(wing, pole):
    """Tip phase, elastic-energy fractions and dry kinetic participation at neutrality."""
    Z = wing.dynamic_stiffness(pole.speed_m_s, 1j * pole.omega_rad_s)
    _, singular, vh = linalg.svd(wing.scale[:, None] * Z * wing.scale)
    q = wing.scale * vh[-1].conj()
    h, p = wing.tip_h @ q, wing.tip_p @ q
    _, dry = linalg.eigh(wing.K, wing.M)
    participation = abs(dry.T @ wing.M @ q) ** 2
    n = wing.r // 2
    fraction = np.real(q[:n].conj() @ wing.K[:n, :n] @ q[:n]) / np.real(q.conj() @ wing.K @ q)
    return dict(
        scaled_singular_min=float(singular[-1]),
        dry_kinetic_fractions=participation / participation.sum(),
        bending_elastic_fraction=float(fraction),
        tip_chord_pitch_over_plunge=float(2 * wing.b * abs(p / h)),
        tip_pitch_minus_down_deg=float(np.angle(p / h, deg=True)),
    )


def _lag_characteristic(wing, speed, lag, wake):
    """Sign and log modulus of det(I - lag * step) up to a constant.

    lag = z^(-1). Retain trailing-edge circulation as an unknown to avoid
    poles from the harmonic wake solve. Multiply each structural column by
    (1+lag)^2 to cancel Newmark denominators even at the Nyquist point.
    wake[i] maps trailing-edge circulation to the bound projected velocities
    with each row behind the TE delayed by the appropriate power of lag[i].
    """
    dt = wing.grid.dx / speed
    after = 1 + lag
    deriv = (2 / dt) * (1 - lag)
    dd = deriv**2
    dv = deriv * after
    dq = after**2
    rate = (1 - lag) * (3 - lag) / (2 * dt)
    h = dv[:, None, None] * wing.vel + (speed * dq)[:, None, None] * wing.angle
    r, n = wing.r, wing.grid.n
    z = np.empty((len(lag), r + n, r + n), complex)
    z[:, :r, :r] = (
        dq[:, None, None] * wing.K
        + dv[:, None, None] * wing.C
        + dd[:, None, None] * wing.M
        + speed * h[:, wing.R0]
        + rate[:, None, None] * h[:, wing.T0]
    )
    z[:, r:, :r] = -h[:, wing.te]
    z[:, :r, r:] = -speed * wake[:, wing.R0] - rate[:, None, None] * wake[:, wing.T0]
    z[:, r:, r:] = np.eye(n) + wake[:, wing.te]
    z[:, :r] *= wing.scale[:, None]
    z[:, :, :r] *= wing.scale
    # Some BLAS builds raise spurious FP flags in complex LU. Check every
    # determinant explicitly, including zero sign and infinite log modulus.
    with np.errstate(invalid="ignore", divide="ignore"):
        phase, logmag = np.linalg.slogdet(z)
    if not np.all(np.isfinite(logmag)) or not np.allclose(abs(phase), 1.0):
        raise ArithmeticError("singular sampled stability contour")
    return phase, logmag


def unstable_count(wing, speeds, samples=8192):
    """Sample a discrete argument-principle count on the unit circle.

    Counts |z|>1 in the *entire* lag polynomial, including the fluid wake.
    Use off-boundary speeds. Reject unresolved phase changes or a disagreement
    on the coarser contour. Like any finite contour it can miss narrow features.
    """
    from scipy import fft

    speeds = np.asarray(speeds, dtype=float)
    if (
        speeds.ndim != 1
        or not len(speeds)
        or not np.all((speeds > 0) & np.isfinite(speeds))
        or type(samples) is not int
        or samples % 4
        or samples <= 2 * wing.grid.steps
    ):
        raise ValueError("use positive speeds and a multiple of four resolving the wake")
    raw = wing._W.swapaxes(0, 1)
    # The full FFT workspace can dominate storage. Keep only real-frequency
    # symmetry and transform in short blocks across TE columns.
    if samples * raw.shape[1] * raw.shape[2] > 24_000_000:
        raise ValueError("contour too large for the verification workspace")
    lag = np.exp(-2j * np.pi * np.arange(samples // 2 + 1) / samples)
    lag[-1] = -1
    rows = np.empty((len(lag), *raw.shape[1:]), complex)
    for j in range(0, raw.shape[2], 4):
        chunk = raw[:, :, j : j + 4]
        wx = np.concatenate((np.zeros_like(chunk[:1]), chunk))
        rows[:, :, j : j + 4] = fft.rfft(wx, n=samples, axis=0, workers=1)

    def wind(values):
        # Clockwise half circle, real polynomial coefficients.
        changes = np.angle(values[1:] * values[:-1].conj())
        winding = -changes.sum() / np.pi
        if winding < -1e-7 or abs(winding - round(winding)) > 1e-7:
            raise ArithmeticError("inconsistent determinant winding")
        return int(round(winding)), float(np.max(abs(changes)))

    result = []
    for speed in speeds:
        out = np.empty_like(lag)
        for i in range(0, len(rows), 128):
            ix = slice(i, i + 128)
            out[ix] = _lag_characteristic(wing, speed, lag[ix], rows[ix])[0]
        count, step = wind(out)
        half, coarse = wind(out[::2])
        if half != count or step >= np.pi / 2:
            raise ArithmeticError("refine the contour or use a speed farther from neutrality")
        result.append(
            dict(
                speed_m_s=float(speed),
                unstable_multipliers=count,
                half_count=half,
                max_phase_step_rad=step,
                half_max_phase_step_rad=coarse,
            )
        )
    return result
