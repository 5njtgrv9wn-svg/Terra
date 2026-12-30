"""Reversible Newmark trials for finite-strain elasticity.

The full-space formulation evaluates the compatible Hex8 operator in
terra.finite. For a small fixed subspace, preintegrating the exact quartic
elastic energy avoids assembling a mesh-sized Newton matrix at every trial.
"""

from __future__ import annotations

from copy import copy
from numbers import Integral

import numpy as np
from scipy import linalg

from . import solid_hex as hex8
from .finite import Finite, _InvalidGeometry
from .solid import Newmark, State, _array, _factor, _freeze

_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))


def _quadratic(finite, vector):
    """Coefficient of t² in the internal force under u=t*vector."""
    solid = finite.solid
    du = vector[solid.edofs].reshape(-1, 8, 3)
    du -= du.mean(axis=1, keepdims=True)
    h = du.swapaxes(-1, -2)[:, None] @ finite._grad
    ht = h.swapaxes(-1, -2)

    def stress(strain):
        components = strain[..., [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
        components[..., 3:] *= 2.0
        second = components @ finite._d.swapaxes(-1, -2)
        return second[..., hex8._TENSOR_INDEX]

    p2 = stress(0.5 * (ht @ h)) + h @ stress(0.5 * (ht + h))
    weighted = finite._w[..., None, None] * p2
    local = (finite._grad @ weighted.swapaxes(-1, -2)).sum(axis=1)
    return np.bincount(solid.edofs.ravel(), weights=local.ravel(), minlength=solid.points.size)


def _enriched(finite, reference, phi, count):
    """Augment a linear span by independent static modal derivatives."""
    n = phi.shape[1]
    if count > n:
        raise ValueError("enrich cannot exceed the number of dry modes")
    mass, free = finite.solid.M, finite.solid.free
    solve = _factor(reference[free][:, free])
    diagonal = [_quadratic(finite, phi[:, i]) for i in range(count)]
    basis = phi
    for i in range(count):
        for j in range(i, count):
            if basis.shape[1] >= len(free):
                break
            rhs = diagonal[i]
            if i != j:
                rhs = _quadratic(finite, phi[:, i] + phi[:, j]) - diagonal[i] - diagonal[j]
            correction = np.zeros(len(phi))
            correction[free] = solve(-rhs[free])
            scale = correction @ (mass @ correction)
            for _ in range(2):
                correction -= basis @ (basis.T @ (mass @ correction))
            remaining = correction @ (mass @ correction)
            if remaining > 1.0e-16 * scale:
                basis = np.column_stack((basis, correction / np.sqrt(remaining)))
    # Diagonalize within the enlarged span. These Ritz modes can differ
    # from the dry eigenvectors of the unrestricted stiffness.
    eig, modes = linalg.eigh(basis.T @ (reference @ basis), basis.T @ (mass @ basis))
    if np.any(eig <= 0):
        raise ValueError("the enriched subspace has nonpositive reference stiffness")
    return np.sqrt(eig) / (2.0 * np.pi), basis @ modes


def _bernstein(values):
    """Transform 27 samples of each triquadratic polynomial to coefficients."""
    v = values.reshape(len(values), 3, 3, 3, -1)
    for axis in (1, 2, 3):
        v = np.moveaxis(np.moveaxis(v, axis, -1) @ hex8._BERNSTEIN.T, -1, axis)
    return v.reshape(values.shape)


def _bounds(x, shapes):
    """Bound each symmetric shape gradient throughout each brick.

    Each entry of det(J) grad_X(phi) is a triquadratic determinant with
    one coordinate replaced. With positive denominator coefficients the
    rational Bernstein representation is a convex combination of matrices.
    """
    jac = x.swapaxes(-1, -2)[:, None] @ hex8._DCHECK
    det = np.linalg.det(jac)
    denominator = _bernstein(det)
    if (denominator <= 1.0e-10 * det.max(axis=1, keepdims=True)).any():
        return None
    param = shapes.swapaxes(-1, -2)[:, None] @ hex8._DCHECK[None, :, None]
    cartesian = param @ np.linalg.inv(jac)[:, :, None]
    numerator = _bernstein(det[..., None, None, None] * cartesian)
    symmetric = 0.5 * (numerator + numerator.swapaxes(-1, -2))
    values = np.linalg.norm(symmetric, axis=(-1, -2)) / denominator[..., None]
    return values.max(axis=(0, 1))


class _Polynomial:
    """Energy U=.5 z(q)^T A z(q), with z=(q, q_i*q_j for i<=j)."""

    def __init__(self, finite, phi):
        n = phi.shape[1]
        self.i, self.j = np.triu_indices(n)
        self.rows = np.arange(n, n + len(self.i))
        self.identity = np.eye(n + len(self.i), n)
        self.gram = np.zeros((len(self.identity),) * 2)
        self.bounds = np.zeros(n)
        weight = 1.0 / (1.0 + (self.i == self.j))
        batch = max(1, min(256, 12000 // len(self.identity)))
        for start in range(0, len(finite.solid.cells), batch):
            part = slice(start, start + batch)
            ids = finite.solid.edofs[part]
            shapes = phi[ids].swapaxes(1, 2).reshape(len(ids), n, 8, 3)
            shapes -= shapes.mean(axis=2, keepdims=True)
            if self.bounds is not None:
                bound = _bounds(finite._x[part], shapes)
                self.bounds = None if bound is None else np.maximum(self.bounds, bound)
            # Gradients H[e,gauss,mode,i,J] in the reference coordinates.
            h = shapes.swapaxes(-1, -2)[:, None] @ finite._grad[part, :, None]
            strain = np.empty((*h.shape[:2], 6, len(self.identity)))
            for k, (a, b) in enumerate(_PAIRS):
                linear = h[..., a, b]
                pair = h[..., a] @ h[..., b].swapaxes(-1, -2)
                if a != b:
                    linear = linear + h[..., b, a]
                    pair = pair + pair.swapaxes(-1, -2)
                strain[:, :, k, :n] = linear
                strain[:, :, k, n:] = weight * pair[..., self.i, self.j]
            stress = finite._d[part, None] @ strain
            stress *= finite._w[part, :, None, None]
            flat = (-1, len(self.identity))
            self.gram += strain.reshape(flat).T @ stress.reshape(flat)
        self.gram = 0.5 * (self.gram + self.gram.T)
        if not np.isfinite(self.gram).all():
            raise FloatingPointError("nonfinite projected elastic energy matrix")

    def certified(self, q):
        # If ||sym(H)||_F < 1 then v.T (I+tH) v > 0 for every nonzero
        # real vector v and 0 <= t <= 1. Thus det(F) cannot cross zero.
        # A strict margin leaves room for floating-point evaluation.
        return self.bounds is not None and self.bounds @ np.abs(q) < 0.9

    def energy(self, q):
        """Evaluate the scalar potential without its gradient or Hessian."""
        z = np.concatenate((q, q[self.i] * q[self.j]))
        return 0.5 * float(z @ (self.gram @ z))

    def evaluate(self, q):
        i, j = self.i, self.j
        z = np.concatenate((q, q[i] * q[j]))
        derivative = self.identity.copy()
        derivative[self.rows, i] = q[j]
        derivative[self.rows, j] += q[i]
        dual = self.gram @ z
        second = np.zeros((len(q), len(q)))
        second[i, j] = dual[len(q) :]
        tangent = derivative.T @ (self.gram @ derivative) + second + second.T
        return 0.5 * float(z @ dual), derivative.T @ dual, tangent


class FiniteNewmark:
    """Average-acceleration dynamics of a finite-deformation Solid.

    A trial is a pure endpoint solve from a given State. Rayleigh damping
    uses M and the compatible tangent at zero displacement. Set modes to
    a count or a compatible (frequencies_Hz, shapes) pair. Optional enrich
    adds static quadratic corrections of the first enrich dry modes.
    """

    def __init__(
        self,
        solid,
        dt,
        *,
        alpha=0.0,
        beta=0.0,
        modes=None,
        enrich=0,
        rtol=1.0e-10,
        atol=1.0e-11,
        max_iter=20,
    ):
        if (
            not np.isfinite([dt, alpha, beta, rtol, atol]).all()
            or dt <= 0
            or not len(solid.free)
            or min(alpha, beta) < 0
            or not 0 <= rtol < 1
            or atol < 0
            or rtol + atol == 0
            or not isinstance(max_iter, Integral)
            or isinstance(max_iter, bool)
            or max_iter < 1
        ):
            raise ValueError("invalid finite dynamics step, damping, supports or Newton controls")
        if (
            not isinstance(enrich, Integral)
            or isinstance(enrich, bool)
            or enrich < 0
            or (enrich and modes is None)
        ):
            raise ValueError("enrich requires a nonnegative integer and a modal basis")
        self.solid, self.dt = solid, float(dt)
        self.alpha, self.beta = float(alpha), float(beta)
        self.rtol, self.atol, self.max_iter = rtol, atol, max_iter
        self.finite = Finite(solid)
        self.frequencies = self.basis = self._poly = None
        self._reference = solid.K
        if solid.enhanced:
            self._reference = self.finite.tangent(np.zeros_like(solid.points))[1]
        if modes is None:
            free = solid.free
            self._mass = solid.M[free][:, free]
            stiffness = self._reference[free][:, free]
        else:
            # Use the linear solver's existing checks on mass, supports and
            # eigenresidual, with the compatible zero-strain reference.
            reference = copy(solid)
            reference.K = self._reference
            dry = Newmark(reference, dt, modes=modes)
            freq, phi = dry.frequencies, dry._phi.T
            if enrich:
                freq, phi = _enriched(self.finite, self._reference, phi, enrich)
            self.frequencies = _freeze(freq)
            self.basis = _freeze(np.ascontiguousarray(phi.T).reshape(-1, *solid.points.shape))
            self._phi = self.basis.reshape(len(freq), -1).T
            mass_phi = solid.M @ self._phi
            self._mass = self._phi.T @ mass_phi
            self._project = linalg.solve(self._mass, mass_phi.T, assume_a="pos")
            stiffness = self._phi.T @ (self._reference @ self._phi)
            # Dense polynomial storage grows quartically with mode count.
            # Larger spaces use the direct projected quadrature instead.
            if len(freq) <= 32:
                self._poly = _Polynomial(self.finite, self._phi)
        self._damping = alpha * self._mass + beta * stiffness
        self._linear = self._mass + 0.5 * dt * self._damping

    def _reduce(self, field, name):
        vec = self.solid._vector(field, name)
        if name != "force" and vec[self.solid.fixed.ravel()].any():
            raise ValueError(f"{name} violates supports")
        if self.basis is None:
            return vec[self.solid.free]
        return (self._phi.T if name == "force" else self._project) @ vec

    def coordinates(self, displacement):
        """Free displacement components or mass-projected basis coordinates."""
        return self._reduce(displacement, "u")

    def expand(self, q):
        """Reconstruct a full nodal field in the chosen subspace."""
        q = _array(q, (self._mass.shape[0],), "coordinates")
        if self.basis is not None:
            return (self._phi @ q).reshape(-1, 3)
        x = np.zeros(self.solid.points.size)
        x[self.solid.free] = q
        return x.reshape(-1, 3)

    def _check(self, q):
        if self._poly is None or not self._poly.certified(q):
            self.finite.gauss(self.expand(q))

    def elastic(self, q):
        """Stored energy, internal force and tangent in solver coordinates."""
        q = _array(q, (self._mass.shape[0],), "coordinates")
        if self._poly is not None:
            self._check(q)
            return self._poly.evaluate(q)
        state = self.finite.gauss(self.expand(q))
        internal = self.finite._internal(state).ravel()
        tangent = self.finite._matrix(state)
        energy = float(state.energy.sum())
        if self.basis is None:
            free = self.solid.free
            return energy, internal[free], tangent[free][:, free]
        return energy, self._phi.T @ internal, self._phi.T @ (tangent @ self._phi)

    def _solve(self, matrix, rhs):
        if self.basis is None:
            return _factor(matrix)(rhs)
        return linalg.solve(matrix, rhs, assume_a="sym")

    def initial(self, force=None, u=None, v=None):
        """Project prescribed data and solve the initial force balance."""
        zero = np.zeros_like(self.solid.points)
        if u is not None and self.basis is not None:
            self.finite.gauss(u)  # do not hide invalid input by projection
        q = self.coordinates(zero if u is None else u)
        dq = self._reduce(zero if v is None else v, "v")
        load = self._reduce(zero if force is None else force, "force")
        internal = self.elastic(q)[1]
        rhs = load - internal - self._damping @ dq
        acceleration = self._solve(self._mass, rhs) if rhs.any() else rhs
        return State(self.expand(q), self.expand(dq), self.expand(acceleration))

    def trial(self, state, force):
        """One implicit endpoint solve. The input state stays at the old time."""
        h = 0.5 * self.dt
        q = self.coordinates(state.u)
        self._check(q)
        velocity = self._reduce(state.v, "v")
        old = self._reduce(state.a, "a")
        vp = velocity + h * old
        up = q + h * (velocity + vp)
        load = self._reduce(force, "force") - self._damping @ vp

        def evaluate(acceleration):
            energy, internal, tangent = self.elastic(up + h * h * acceleration)
            return energy, load - self._linear @ acceleration - internal, tangent

        a = old
        try:
            energy, residual, tangent = evaluate(a)
        except _InvalidGeometry:
            # Start Newton at the old geometry if extrapolation inverts a brick.
            a = (q - up) / (h * h)
            energy, residual, tangent = evaluate(a)
        load_norm = np.linalg.norm(load)
        for iteration in range(self.max_iter + 1):
            norm = np.linalg.norm(residual)
            tolerance = self.atol + self.rtol * max(load_norm, np.linalg.norm(self._linear @ a))
            if norm <= tolerance:
                return State(self.expand(up + h * h * a), self.expand(vp + h * a), self.expand(a))
            if iteration == self.max_iter:
                raise RuntimeError(
                    f"finite Newmark trial failed after {iteration} updates, "
                    f"residual {norm:g} exceeds {tolerance:g}"
                )
            direction = self._solve(self._linear + h * h * tangent, residual)
            slope = direction @ residual
            for halving in range(24):
                scale = 0.5**halving
                da = scale * direction
                try:
                    new_energy, new_residual, new_tangent = evaluate(a + da)
                except _InvalidGeometry:
                    continue
                work = da @ (load - self._linear @ (a + 0.5 * da))
                change = new_energy - energy - h * h * work
                if np.linalg.norm(new_residual) <= (1.0 - 1e-4 * scale) * norm or (
                    slope > 0 and change <= -1e-4 * scale * h * h * slope
                ):
                    a = a + da
                    energy, residual, tangent = new_energy, new_residual, new_tangent
                    break
            else:
                raise RuntimeError("finite Newmark line search failed, reduce the time step")

    def energy(self, state):
        """Kinetic and stored energy of a state in this solver's space, in J."""
        if self._poly is not None:
            q = self.coordinates(state.u)
            self._check(q)
            velocity = self._reduce(state.v, "v")
            return 0.5 * float(velocity @ (self._mass @ velocity)), self._poly.energy(q)
        v = self.solid._vector(state.v, "v")
        return 0.5 * float(v @ (self.solid.M @ v)), self.finite.energy(state.u)

    def work(self, before, after, force_before, force_after):
        """Endpoint work balance in J. Supply total loads at both stations."""
        force = 0.5 * (
            self.solid._vector(force_before, "force_before")
            + self.solid._vector(force_after, "force_after")
        )
        du = (after.u - before.u).ravel()
        v = 0.5 * (after.v + before.v).ravel()
        internal = 0.5 * (self.finite.internal(before.u) + self.finite.internal(after.u))
        kinetic, elastic = np.subtract(self.energy(after), self.energy(before))
        applied = du @ force
        damped = du @ (self.alpha * (self.solid.M @ v) + self.beta * (self._reference @ v))
        stored = du @ internal.ravel()
        return {
            "applied_J": float(applied),
            "damping_J": float(damped),
            "kinetic_change_J": float(kinetic),
            "elastic_change_J": float(elastic),
            "equilibrium_defect_J": float(kinetic + damped + stored - applied),
            "quadrature_defect_J": float(elastic - stored),
            "energy_defect_J": float(kinetic + elastic + damped - applied),
        }
