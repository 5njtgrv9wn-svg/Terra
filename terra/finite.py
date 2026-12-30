"""Static total-Lagrangian Hex8 elasticity with a St Venant–Kirchhoff law.

Use a Solid for reference geometry, constitutive matrices and supports.
Interpolation here is always compatible, with eight Gauss points per cell.
External nodal loads are fixed in the global frame during each solve.
"""

from __future__ import annotations

from numbers import Integral
from typing import NamedTuple

import numpy as np

from . import solid_hex as hex8
from .solid import Solid, _assemble, _factor


class Quadrature(NamedTuple):
    """Finite tensors at the reference quadrature points and weights in m³."""

    F: np.ndarray
    E: np.ndarray
    S: np.ndarray
    weights: np.ndarray

    @property
    def first_piola(self):
        return self.F @ self.S

    @property
    def cauchy(self):
        return (self.first_piola @ self.F.swapaxes(-1, -2)) / np.linalg.det(self.F)[..., None, None]

    @property
    def energy(self):
        """Stored energy integrated per cell, in J."""
        return 0.5 * np.einsum("eqij,eqij,eq->e", self.S, self.E, self.weights)


class _InvalidGeometry(ValueError):
    """A trial deformation is inverted or numerically degenerate."""


class Finite:
    """Compatible Hex8 finite-strain operators and damped static Newton solve.

    tangent, internal and gauss act on all nodes, independent of supports.
    static enforces the homogeneous component constraints of the input Solid.
    """

    def __init__(self, solid: Solid):
        self.solid = solid
        x = solid.points[solid.cells]
        self._x = x - x.mean(axis=1, keepdims=True)
        jac = self._x.swapaxes(-1, -2)[:, None] @ hex8._DN
        self._grad = hex8._DN @ np.linalg.inv(jac)
        # The law acts on Green strain in the original material directions.
        self._d = solid._d * solid._stiffness[:, None, None]
        self._w = solid._weights.copy()
        self._w.setflags(write=False)

    def gauss(self, u):
        """Return F, Green strain E, second Piola stress S and volume weights."""
        solid = self.solid
        du = solid._vector(u, "u")[solid.edofs].reshape(-1, 8, 3)
        du -= du.mean(axis=1, keepdims=True)
        # Reference determinants are positive by construction. Positivity of
        # the current map throughout the cell then guarantees det(F) > 0.
        try:
            hex8._check_geometry(self._x + du, 0)
        except ValueError as error:
            raise _InvalidGeometry(f"invalid deformed geometry: {error}") from error
        h = du.swapaxes(-1, -2)[:, None] @ self._grad
        ht = h.swapaxes(-1, -2)
        # Expansion avoids subtracting I from F.T @ F at very small loads.
        green = 0.5 * (h + ht + ht @ h)
        strain = green[..., [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
        strain[..., 3:] *= 2.0
        stress = strain @ self._d.swapaxes(1, 2)
        if not np.isfinite(stress).all():
            raise FloatingPointError("nonfinite second Piola stress")
        return Quadrature(h + np.eye(3), green, stress[..., hex8._TENSOR_INDEX], self._w)

    def energy(self, u):
        """Total stored energy in J, excluding work of external loads."""
        return float(self.gauss(u).energy.sum())

    def _internal(self, state):
        weighted = self._w[..., None, None] * state.first_piola
        local = (self._grad @ weighted.swapaxes(-1, -2)).sum(axis=1)
        values = np.bincount(
            self.solid.edofs.ravel(), weights=local.ravel(), minlength=self.solid.points.size
        )
        return values.reshape(-1, 3)

    def internal(self, u):
        """Internal nodal forces in N, including restrained components."""
        return self._internal(self.gauss(u))

    def _matrix(self, state):
        # For nodal variation v, dE = sym(F.T @ grad(v)). Each block of
        # the compatible B operator therefore acquires a right factor F.T.
        solid = self.solid
        blocks = np.empty_like(solid._ke)
        for start in range(0, len(blocks), 256):
            part = slice(start, start + 256)
            g = self._grad[part]
            w = self._w[part, :, None, None]
            b = hex8._strain(g).reshape(-1, 8, 6, 8, 3)
            b = (b @ state.F[part, :, None].swapaxes(-1, -2)).reshape(-1, 8, 6, 24)
            ke = hex8._integrate(b, b, w * self._d[part, None])
            # The variation of F in P = F S gives the initial-stress term
            # (grad Na).T S (grad Nb) times the 3 by 3 identity.
            kg = (g @ (w * state.S[part]) @ g.swapaxes(-1, -2)).sum(axis=1)
            for i in range(3):
                ke[:, i::3, i::3] += kg
            blocks[part] = 0.5 * (ke + ke.swapaxes(1, 2))
        return _assemble(blocks, solid.edofs, np.ones(len(blocks)), solid.points.size)

    def tangent(self, u):
        """Return full internal forces (n,3) and their symmetric CSR derivative."""
        state = self.gauss(u)
        return self._internal(state), self._matrix(state)

    def _advance(self, u, state, force, residual, direction):
        free = self.solid.free
        energy, norm = state.energy.sum(), np.linalg.norm(residual)
        descent = residual @ direction
        work = force @ direction
        for backtrack in range(24):
            scale = 0.5**backtrack
            trial = u.copy()
            trial.ravel()[free] += scale * direction
            try:
                next_state = self.gauss(trial)
            except _InvalidGeometry:
                continue
            internal = self._internal(next_state).ravel()[free]
            defect = np.linalg.norm(force - internal)
            # Potential descent can allow bending steps where a temporary
            # membrane imbalance grows. Residual descent also works near
            # equilibrium, where subtracting two potentials loses accuracy.
            change = next_state.energy.sum() - energy - scale * work
            if defect <= (1.0 - 1.0e-4 * scale) * norm or (
                descent > 0.0 and change <= -1.0e-4 * scale * descent
            ):
                return trial, next_state, internal
        raise RuntimeError("finite-strain Newton line search failed, check loads and step size")

    def static(self, force, initial=None, *, steps=1, rtol=1.0e-9, atol=1.0e-11, max_iter=35):
        """Solve under dead nodal forces, optionally in equal load increments.

        The first load station is the internal force at the initial guess.
        Convergence uses the L2 force residual on the free components in N.
        """
        if any(
            isinstance(x, bool) or not isinstance(x, Integral) or x <= 0 for x in (steps, max_iter)
        ):
            raise ValueError("steps and max_iter must be positive integers")
        if not np.isfinite([rtol, atol]).all() or min(rtol, atol) < 0 or max(rtol, atol) == 0:
            raise ValueError("use nonnegative finite tolerances with at least one positive")
        solid = self.solid
        free = solid.free
        final = solid._vector(force, "force")[free]
        if initial is None:
            u = np.zeros(solid.points.shape)
        else:
            u = solid._vector(initial, "initial").copy().reshape(-1, 3)
            if u[solid.fixed].any():
                raise ValueError("initial displacement violates supports")
        if not len(free):
            return u
        solid._supports()
        state = self.gauss(u)
        origin = internal = self._internal(state).ravel()[free]
        for step in range(1, steps + 1):
            target = final if step == steps else origin + (step / steps) * (final - origin)
            tolerance = atol + rtol * np.linalg.norm(target)
            for iteration in range(max_iter + 1):
                residual = target - internal
                norm = np.linalg.norm(residual)
                if norm <= tolerance:
                    break
                if iteration == max_iter:
                    raise RuntimeError(
                        f"finite-strain step {step}/{steps} failed after {iteration} updates, "
                        f"residual {norm:g} N exceeds {tolerance:g} N"
                    )
                tangent = self._matrix(state)[free][:, free]
                direction = _factor(tangent)(residual)
                u, state, internal = self._advance(u, state, target, residual, direction)
        return u
