"""Linear aeroelastic screening independent of the moving-wall LES.

Project unsteady, incompressible thin-airfoil loads on arbitrary bending
and torsion trial functions. Bracket growth using two Wagner lags, then
solve the neutral harmonic equations with the full Theodorsen function.
Small disturbances, attached flow, unswept constant chord, no tip correction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize, special

# Jones approximation of Wagner's indicial response, time in semichords.
WEIGHT = np.array([0.165, 0.335])
DECAY = np.array([0.0455, 0.3])


def theodorsen(k):
    """Transfer for exp(+i omega t), k=omega b/U."""
    if not 0 <= k < np.inf:
        raise ValueError("expected a finite nonnegative reduced frequency")
    if k == 0:
        return 1.0 + 0.0j
    h = special.hankel2(1, k)
    return h / (h + 1j * special.hankel2(0, k))


@dataclass(frozen=True)
class Boundary:
    speed: float  # m/s
    omega: float  # rad/s
    k: float
    residual: float  # minimum singular value in normalized coordinates


class Strips:
    """Galerkin projection for a set of sections at quadrature stations.

    H @ q is plunge / semichord, positive down. P @ q is pitch in radians,
    positive nose up. The axis x/c=(a+1)/2 is measured from the leading edge.
    M,K,C use the same generalized coordinates as H,P.
    """

    def __init__(self, *, b, a, rho, M, K, H, P, weights, C=None):
        if not (0 < b < np.inf and 0 < rho < np.inf and -1 <= a <= 1):
            raise ValueError("invalid semichord, density or elastic axis")
        m, k, h, p, w = [np.asarray(x, dtype=float) for x in (M, K, H, P, weights)]
        damp = np.zeros_like(m) if C is None else np.asarray(C, dtype=float)
        n = len(m)
        if (
            not n
            or m.shape != (n, n)
            or k.shape != m.shape
            or damp.shape != m.shape
            or w.ndim != 1
            or not len(w)
            or np.any(w <= 0)
            or h.shape != (len(w), n)
            or p.shape != h.shape
            or not all(np.isfinite(x).all() for x in (m, k, h, p, w, damp))
        ):
            raise ValueError("inconsistent mode matrices or quadrature")
        for mat in (m, k):
            if not np.allclose(mat, mat.T) or np.min(np.linalg.eigvalsh(mat)) <= 0:
                raise ValueError("M and K must be symmetric positive definite")
        self.b, self.a, self.rho = b, a, rho
        self.dry_M, self.H, self.P, self.weights = m.copy(), h.copy(), p.copy(), w.copy()
        self.K, self.C = k.copy(), damp.copy()

        # Virtual work conjugate of [h/b,alpha] is [-b L, M_ea].
        def integral(x, y):
            return np.pi * rho * b**4 * (x.T * w) @ y

        self.M = m + integral(h - a * p, h - a * p) + integral(p, p) / 8
        self.D = integral(h + (0.5 - a) * p, p)
        # Generalized circulatory terms for U/b * C(k) * [B1 q' + U/b B0 q].
        lift = h - (0.5 + a) * p
        self.B1 = 2 * integral(lift, h + (0.5 - a) * p)
        self.B0 = 2 * integral(lift, p)
        self._scale = 1 / np.sqrt(np.diag(k))

    def dynamic_stiffness(self, speed, omega):
        u = speed / self.b
        if not 0 < u < np.inf:
            raise ValueError("positive speed required")
        s = 1j * omega
        return (
            self.K
            + s * (self.C + u * self.D)
            + s * s * self.M
            + u * theodorsen(omega / u) * (s * self.B1 + u * self.B0)
        )

    def state_matrix(self, speed):
        """First order ODE for [q, qdot, lag1, lag2]."""
        if not 0 < speed < np.inf:
            raise ValueError("positive speed required")
        n, u = len(self.M), speed / self.b
        A = np.zeros((4 * n, 4 * n))
        A[:n, n : 2 * n] = np.eye(n)
        B = np.hstack([u * self.B0, self.B1])
        A[n : 2 * n, : 2 * n] = (
            -np.hstack([self.K, self.C + u * self.D]) - (1 - WEIGHT.sum()) * u * B
        )
        for j, (weight, decay) in enumerate(zip(WEIGHT, DECAY)):
            idx = slice((2 + j) * n, (3 + j) * n)
            A[n : 2 * n, idx] = -weight * u * np.eye(n)
            A[idx, : 2 * n] = decay * u * B
            A[idx, idx] = -decay * u * np.eye(n)
        A[n : 2 * n] = linalg.solve(self.M, A[n : 2 * n], assume_a="pos")
        return A

    def growth(self, speed):
        """Rightmost oscillatory Jones eigenvalue, in inverse seconds.

        A real mode reaching zero is static divergence. Report it separately.
        """
        ev = linalg.eigvals(self.state_matrix(speed))
        oscillatory = ev[ev.imag > 1e-6]
        if not len(oscillatory):
            raise ValueError("no oscillatory mode")
        return complex(oscillatory[np.argmax(oscillatory.real)])

    def divergence_speed(self):
        eig = linalg.eigvals(-self.B0, self.K)
        keep = eig[(abs(eig.imag) < 1e-8 * abs(eig.real)) & (eig.real > 0)].real
        return self.b / np.sqrt(max(keep)) if keep.size else float("inf")

    def neutral(self, low, high):
        """Return the bracketed Jones crossing and its exact wake refinement.

        Sweep speeds first to identify the desired branch. This is a local
        neutral solve, not a proof that all lower speeds are stable.
        """
        if not (0 < low < high < self.divergence_speed()):
            raise ValueError("use an increasing, positive bracket below divergence")
        if self.growth(low).real >= 0 or self.growth(high).real <= 0:
            raise ValueError("expected an oscillatory decay-to-growth crossing")
        u0 = optimize.brentq(lambda u: self.growth(u).real, low, high, xtol=1e-10)
        lam = self.growth(u0)
        w0 = lam.imag
        jones = Boundary(u0, w0, w0 * self.b / u0, abs(lam.real) / w0)

        def matrix(u, w):
            return self._scale[:, None] * self.dynamic_stiffness(u, w) * self._scale

        # Solve a bordered eigenproblem. This avoids a determinant with
        # scale that changes by orders of magnitude as modes are added.
        left, _, vh = linalg.svd(matrix(u0, w0))
        z = np.zeros((len(self.M) + 1,) * 2, dtype=complex)
        z[:-1, -1] = left[:, -1]
        z[-1, :-1] = vh[-1]
        rhs = np.eye(len(z))[:, -1]

        def defect(log_uw):
            z[:-1, :-1] = matrix(*np.exp(log_uw))
            eta = linalg.solve(z, rhs)[-1]
            return np.array([eta.real, eta.imag])

        result = optimize.root(defect, np.log([u0, w0]), tol=1e-11)
        u, w = np.exp(result.x)
        residual = linalg.svdvals(matrix(u, w))[-1]
        if not (low <= u <= high and residual < 1e-8 and 0.5 * w0 < w < 1.5 * w0):
            raise ValueError("neutral harmonic root uncertain, inspect the bracket and mode")
        return jones, Boundary(float(u), float(w), float(w * self.b / u), float(residual))


def typical_section(*, b, a, x_alpha, r_alpha, mass_ratio, omega_b, omega_alpha):
    """Undamped section with specified m/(pi rho b²) and uncoupled rad/s."""
    if min(r_alpha, mass_ratio, omega_b, omega_alpha) <= 0:
        raise ValueError("invalid section properties")
    # rho cancels in the determinant for the prescribed mass ratio.
    scale = mass_ratio * np.pi * b**4
    return Strips(
        b=b,
        a=a,
        rho=1.0,
        M=scale * np.array([[1, x_alpha], [x_alpha, r_alpha**2]]),
        K=scale * np.diag([omega_b**2, (r_alpha * omega_alpha) ** 2]),
        H=[[1, 0]],
        P=[[0, 1]],
        weights=[1],
    )


def bollay_brown():
    """Wing II from NACA TN 2533 Table X. Radius of gyration was assumed."""
    return typical_section(
        b=3.375 * 0.0254,
        a=-0.29,
        x_alpha=0.228,
        r_alpha=0.5,
        mass_ratio=161.2,
        omega_b=80.3,
        omega_alpha=87.2,
    )


def cantilever_shapes(s, modes, L):
    """Bending, torsion and their spatial derivatives at relative span stations."""
    s = np.asarray(s, dtype=float).reshape(-1, 1)
    beta = np.array(
        [
            optimize.brentq(lambda x: np.cos(x) * np.cosh(x) + 1, i * np.pi, (i + 1) * np.pi)
            for i in range(modes)
        ]
    )
    denom = np.sinh(beta) + np.sin(beta)
    eta = (np.cosh(beta) + np.cos(beta)) / denom
    v = s * beta
    # Rewrite cosh(v) - eta sinh(v) before evaluation. For the higher
    # harmonics those two terms nearly cancel at the tip.
    difference = (np.sin(beta) - np.cos(beta) - np.exp(-beta)) / denom
    hyp = 0.5 * (difference * np.exp(v) + (1.0 + eta) * np.exp(-v))
    trig = np.cos(v) - eta * np.sin(v)
    bend = hyp - trig
    d2 = (hyp + trig) * (beta / L) ** 2
    k = np.pi * (np.arange(modes) + 0.5)
    twist = np.sin(s * k)
    d1 = np.cos(s * k) * (k / L)
    h = np.hstack([bend, np.zeros_like(twist)])
    p = np.hstack([np.zeros_like(bend), twist])

    return h, p, d2, d1


def goland(modes=4, *, rho=1.225, gj=9.87e5):
    """Goland cantilever. Equal numbers of dry bending and torsion basis functions.

    Parameters from Aerospace 9 (2022) 483, Table 1. Unsteady 2-D strips,
    with spanwise-coupled Euler-Bernoulli bending and Saint-Venant torsion.
    """
    if type(modes) is not int or not 1 <= modes <= 6:
        raise ValueError("use 1 to 6 modes of each family")
    L, b, a = 6.096, 0.9144, 2 * 0.33 - 1
    m, e, inertia, ei = 35.71, (0.43 - 0.33) * 2 * b, 8.64, 9.77e6
    t, w = np.polynomial.legendre.leggauss(64)
    s, weights = ((t + 1) / 2)[:, None], w * L / 2
    h, p, d2, d1 = cantilever_shapes(s, modes, L)

    # Symmetric Gram products prevent off-diagonal cancellation error
    # being amplified by the dimensional stiffness scale.
    def gram(x):
        y = np.sqrt(weights[:, None]) * x
        return y.T @ y

    M = m * gram(b * h + e * p) + (inertia - m * e**2) * gram(p)
    K = linalg.block_diag(ei * b * b * gram(d2), gj * gram(d1))
    return Strips(b=b, a=a, rho=rho, M=M, K=K, H=h, P=p, weights=weights)


def elastic_wing(mesh, modes, rho, *, chord, axis=0.35, alpha=0.0, beta=0.0):
    """Project straight, zero-incidence Terra Hex8 wing modes onto strips.

    Retains spanwise variation of section plunge and twist. Section camber
    and in-plane deformation are not fed to thin-airfoil aerodynamics.
    """
    freq, shapes = modes
    if not 0 < axis < 1 or min(alpha, beta) < 0:
        raise ValueError("invalid axis or damping")
    # Interior nodes may be absent in a compact cut. Only the two wet
    # edges enter this section approximation.
    ids = mesh.indices[[0, -1], :, :]
    if np.any(ids < 0):
        raise ValueError("the leading and trailing edge nodes must be retained")
    xyz = mesh.points[ids].mean(axis=2)
    if np.max(abs(xyz[..., 2])) > 1e-8 * chord:
        raise ValueError("use a zero-incidence reference wing")
    z = shapes[:, ids, 2].mean(axis=-1)
    x0, x1 = xyz[0, :, 0], xyz[-1, :, 0]
    b = chord / 2
    pitch = (z[:, 0, :] - z[:, -1, :]) / (x1 - x0)
    # z(x) = -h - (x-x_ea)*pitch, hence h vanishes for rigid pitch.
    plunge = (-z[:, 0, :] - (x0 - axis * chord) * pitch) / b
    dy = np.diff(xyz[0, :, 1])
    w = np.r_[dy, 0] * 0.5 + np.r_[0, dy] * 0.5
    M, K = np.eye(len(freq)), np.diag((2 * np.pi * freq) ** 2)
    return Strips(
        b=b,
        a=2 * axis - 1,
        rho=rho,
        M=M,
        K=K,
        H=plunge.T,
        P=pitch.T,
        weights=w,
        C=alpha * M + beta * K,
    )
