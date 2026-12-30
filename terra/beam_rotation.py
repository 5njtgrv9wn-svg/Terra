"""Inextensible planar cantilever with finite cross-section rotations.

Modal coordinates give the angle of the centerline tangent and the twist
about that tangent. A common displacement Jacobian maps velocities, forces
and the inertia of fictitious fluid inside an immersed surface.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg, sparse

from .beam_wing import BeamDynamics, _stations
from .mount import MountState


def _antiderivative(nodes, weights, targets, span):
    """Integrate the interpolant on Legendre nodes from the root to each target."""
    order = len(nodes)
    val = np.polynomial.legendre.legvander(nodes, order - 1)
    basis = np.polynomial.legendre.legvander(2 * targets / span - 1, order)
    # Integral of (2j+1) P_j is P_(j+1) - P_(j-1), j >= 1.
    primitives = basis[:, 1:].copy()
    primitives[:, 0] += 1
    primitives[:, 1:] -= basis[:, :-2]
    return (span / 4) * (primitives @ val.T) * weights


class RotatingBeam(BeamDynamics):
    """Planar bending and free twist with constant material EI and GJ.

    The inherited M, dry_M, M_displaced and phi describe the *undeformed*
    beam. Use inertia, generalized_load and energy at finite displacements.
    Trapezoidal integration takes endpoint nodal forces.
    """

    trial_interval = None

    def __init__(self, c, mesh, beam, count, damping):
        if beam.compression_g != 0 or c.outer_time_scheme != "endpoint":
            raise ValueError("rotating cantilever requires endpoint loads and no preload")
        super().__init__(c, mesh, beam, count, damping)
        self._r = len(self.K)
        self._h = 0.5 * self.dt
        self._implicit = self._h * self.C + self._h**2 * self.K

        # Evaluate centerline and frame at both the integration stations
        # and the actual wet stations. All angular maps are fixed in material
        # coordinates, including when the centerline bends.
        nodes, weights = np.polynomial.legendre.leggauss(64)
        k = len(nodes)
        gy = (nodes + 1) * beam.span / 2
        self._ng = k
        stations = np.r_[gy, self.y]
        self._n = n = len(stations)
        _, theta, slope, _, _ = _stations(gy, beam, count)
        self._B = np.vstack((slope, self.slope))
        self._P = np.vstack((theta[:, count:], self.theta[:, count:]))
        self._int = _antiderivative(nodes, weights, stations, beam.span)

        # A section field consists of three arrays of Cartesian vectors:
        # translation of the spar, chord change, and normal change. A maps
        # these to all wet nodes with the same scalar weights on x,y,z.
        x, y, z = mesh.points.T
        ix = np.searchsorted(self.y, y)
        j = k + ix
        arm = x - beam.axis
        rows = np.tile(np.arange(len(x)), 3)
        cols = np.r_[j, n + j, 2 * n + j]
        A = sparse.csr_matrix((np.r_[np.ones_like(x), arm, z], (rows, cols)), shape=(len(x), 3 * n))
        self._A = A
        self._At = A.T.tocsr()
        self._station = ix
        self._arm = arm
        self._z = z

        # T = sum_s m_s (|r' + e d'|² + r_G² |d'|²)/2, where a prime
        # here denotes a time derivative. G acts on each Cartesian component.
        e = beam.offset
        terms = np.array([[1, e, 0], [e, e**2 + beam.radius**2, 0], [0, 0, 0]])
        line = sparse.diags(
            np.r_[beam.line_mass * beam.span * 0.5 * weights, np.zeros(len(self.y))]
        )
        self._dry = sparse.kron(terms, line, format="csr")
        self._metric = self._dry
        if c.displaced_mass:
            # The volume's consistent mass is kron(M_node, I_3). Collapse
            # exactly to the section variables, retaining all inter-node terms.
            self._metric = self._dry - self._At @ (self.solid.fluid_inertia[::3, ::3] @ A)
        if not np.allclose(self._int[k:] @ slope, self.h[:, :count], rtol=1e-10, atol=2e-13):
            raise ArithmeticError("cantilever quadrature failed the small-angle check")

    def _check(self, *args):
        if any(np.shape(x) != (self._r,) or not np.isfinite(x).all() for x in args):
            raise ValueError("expected finite generalized vectors")

    def angles(self, q):
        """Down-positive tangent angle and nose-up twist at the wet stations."""
        self._check(q)
        return self.slope @ q[: self.count], self.theta @ q

    def axis_z(self, q):
        """Vertical location in metres of the spar at each wet station."""
        self._check(q)
        beta = self._B[: self._ng] @ q[: self.count]
        return -(self._int[self._ng :] @ np.sin(beta))

    def max_rotation(self, q):
        """Maximum principal frame rotation in radians at the wet stations."""
        beta, theta = self.angles(q)
        a, b = 0.5 * beta, 0.5 * theta
        vector = np.hypot(np.sin(a), np.cos(a) * np.sin(b))
        return float(2 * np.max(np.arctan2(vector, abs(np.cos(a) * np.cos(b)))))

    def min_section_jacobian(self, q):
        """Minimum volume Jacobian of the continuous section map at wet nodes."""
        self._check(q)
        return self._minimum(q, self.theta @ q)

    def _minimum(self, q, theta):
        kappa = (self.curvature @ q[: self.count])[self._station]
        s, c = np.sin(theta)[self._station], np.cos(theta)[self._station]
        return float(np.min(1 + kappa * (self._z * c - self._arm * s)))

    def _frame(self, q, v):
        """Return section displacement x, J = dx/dq and convective x'' = dJ/dt v."""
        self._check(q, v)
        n, k, r = self._n, self._ng, self.count
        beta, theta = self._B @ q[:r], self._P @ q[r:]
        if self._minimum(q, theta[k:]) <= 0:
            raise ValueError("rotating cantilever has an inverted section")
        sb, cb = np.sin(beta), np.cos(beta)
        st, ct = np.sin(theta), np.cos(theta)
        # Orthonormal tangent, untwisted normal, chord and normal.
        tangent = np.column_stack((np.zeros(n), cb, -sb))
        up = np.column_stack((np.zeros(n), sb, cb))
        chord = np.column_stack((ct, -sb * st, -cb * st))
        normal = np.column_stack((st, sb * ct, cb * ct))
        # Avoid subtracting two large positions when the displacement is tiny.
        x = np.empty((3 * n, 3))
        db, dt = -2 * np.sin(0.5 * beta) ** 2, -2 * np.sin(0.5 * theta) ** 2
        x[:n, 0] = 0
        x[:n, 1:] = self._int @ np.column_stack((db[:k], -sb[:k]))
        x[n : 2 * n] = chord
        x[n : 2 * n, 0] = dt
        x[2 * n :] = normal
        x[2 * n :, 2] = db * ct + dt

        # d(tangent)/d(beta) = -up. The section rotates about the bent
        # tangent so that d(chord)/d(theta) = -normal, d(normal)/d(theta) = chord.
        J = np.zeros((3 * n, 3, 2 * r))
        line = -up[:k, :, None] * self._B[:k, None, :]
        J[:n, :, :r] = (self._int @ line.reshape(k, -1)).reshape(n, 3, r)
        direction = tangent[:, :, None] * self._B[:, None, :]
        J[n : 2 * n, :, :r] = -st[:, None, None] * direction
        J[2 * n :, :, :r] = ct[:, None, None] * direction
        J[n : 2 * n, :, r:] = -normal[:, :, None] * self._P[:, None, :]
        J[2 * n :, :, r:] = chord[:, :, None] * self._P[:, None, :]

        # Hessian contraction along v. Mixed beta/theta terms include
        # both ways the rotating twist axis enters the acceleration.
        bd, td = self._B @ v[:r], self._P @ v[r:]
        spin = up * bd[:, None] ** 2
        cross = tangent * (2 * bd * td)[:, None]
        acc = np.empty_like(x)
        acc[:n] = -self._int @ (tangent[:k] * bd[:k, None] ** 2)
        acc[n : 2 * n] = st[:, None] * spin - ct[:, None] * cross - chord * td[:, None] ** 2
        acc[2 * n :] = -ct[:, None] * spin - st[:, None] * cross - normal * td[:, None] ** 2
        return x, J.reshape(-1, 2 * r), acc.ravel()

    def _operators(self, J, convective, dry=False):
        metric = self._dry if dry else self._metric
        weighted = (metric @ J.reshape(3 * self._n, -1)).reshape(J.shape)
        mass = J.T @ weighted
        return 0.5 * (mass + mass.T), weighted.T @ convective

    def inertia(self, q, v, *, dry=False):
        """Return M(q), g(q,v) in M a + g + C v + K q = J_nodes(q)^T f."""
        _, J, bias = self._frame(q, v)
        return self._operators(J, bias, dry)

    def jacobian(self, q):
        """Wet displacement derivatives in (coordinate, node, xyz) order."""
        _, J, _ = self._frame(q, np.zeros(self._r))
        return (self._A @ J.reshape(3 * self._n, -1)).reshape(-1, 3, self._r).transpose(2, 0, 1)

    def _project(self, force):
        if force.shape != self.solid.points.shape or not np.isfinite(force).all():
            raise ValueError("expected a finite force vector at every wet node")
        return (self._At @ force).ravel()

    def generalized_load(self, state, force):
        """Project spatial forces with the instantaneous kinematic Jacobian."""
        _, J, _ = self._frame(state.q, state.qv)
        return J.T @ self._project(force)

    def displaced_load(self, state):
        """Inertia to add to the raw fluid reaction for the dry-mass equation."""
        if self._metric is self._dry:
            return np.zeros(self._r)
        force = (self.solid.fluid_inertia @ state.a.ravel()).reshape(-1, 3)
        return self.generalized_load(state, force)

    def _expand(self, q, v, a, frame):
        x, J, bias = frame
        fields = np.column_stack((x, (J @ v).reshape(-1, 3), (J @ a + bias).reshape(-1, 3)))
        u, vel, acc = (np.ascontiguousarray(z) for z in np.split(self._A @ fields, 3, axis=1))
        return MountState(u, vel, acc, q, v, a)

    def _state(self, q, v, a):
        self._check(a)
        return self._expand(q, v, a, self._frame(q, v))

    def energy(self, state):
        """Effective kinetic and elastic energy, consistent with the wet equation."""
        M, _ = self.inertia(state.q, state.qv)
        return 0.5 * state.qv @ M @ state.qv, 0.5 * state.q @ self.K @ state.q

    def trial(self, state, force):
        """Reversible Newmark average-acceleration trial with an endpoint residual check."""
        h = self._h
        vp = state.qv + h * state.qa
        qp = state.q + h * (state.qv + vp)
        projected = self._project(force)
        a = state.qa
        for _ in range(16):
            q, v = qp + h * h * a, vp + h * a
            frame = self._frame(q, v)
            _, J, bias = frame
            M, g = self._operators(J, bias)
            if self._metric is not self._dry:
                linalg.cholesky(M)
            inertia = M @ a
            load = J.T @ projected
            spring, damper = self.K @ q, self.C @ v
            residual = inertia + g + spring + damper - load
            if not np.isfinite(residual).all():
                raise ArithmeticError("nonfinite finite-rotation beam residual")
            scale = abs(inertia) + abs(g) + abs(spring) + abs(damper) + abs(load)
            if np.all(abs(residual) <= 1e-13 + 2e-12 * scale):
                return self._expand(q, v, a, frame)
            # Refresh inertia at every iterate. The left hand side here is
            # the search matrix. Acceptance uses the full residual above.
            factor = linalg.cho_factor(M + self._implicit)
            a = a - linalg.cho_solve(factor, residual)
        raise RuntimeError("finite-rotation beam endpoint failed to converge")

    def work_diagnostic(self, old, new, f0, f1):
        """Split the physical work defect into endpoint and quadrature contributions."""

        def terms(s, f):
            _, J, b = self._frame(s.q, s.qv)
            M, g = self._operators(J, b)
            kinetic = 0.5 * s.qv @ M @ s.qv
            return J.T @ self._project(f), M @ s.qa + g, kinetic

        Q0, R0, T0 = terms(old, f0)
        Q1, R1, T1 = terms(new, f1)
        dq = new.q - old.q
        nodal = 0.5 * np.sum((f0 + f1) * (new.u - old.u))
        gen = 0.5 * (Q0 + Q1) @ dq
        kinetic = 0.5 * (R0 + R1) @ dq
        potential = 0.5 * (new.q + old.q) @ self.K @ dq
        loss = self.dissipation(old, new)
        return dict(
            nodal_work_J=float(nodal),
            generalized_work_J=float(gen),
            work_gap_J=float(gen - nodal),
            inertia_gap_J=float(T1 - T0 - kinetic),
            residual_work_J=float(kinetic + potential + loss - gen),
            energy_error_J=float(T1 - T0 + potential + loss - nodal),
        )
