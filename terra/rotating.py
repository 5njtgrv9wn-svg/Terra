"""Finite rigid rotations of an elastically deforming, spring-supported wing.

Elastic modes remain linear in axes that rotate with the support. Project the
consistent mass on a constant basis once. Evaluation of the material
acceleration, including the two convective terms, then needs only small dense
matrices. No differentiation of a measured displacement history is used.
"""

from __future__ import annotations

from math import cos, sin

import numpy as np
from scipy import linalg

from .mount import MountedWing, MountState, RigidVolume


def generator(x):
    """The skew map e_y × x for positive nose-up rotation."""
    return np.stack((x[..., 2], np.zeros_like(x[..., 0]), -x[..., 0]), axis=-1)


def rotate(x, angle):
    s, c = sin(angle), cos(angle)
    return np.stack(
        (c * x[..., 0] + s * x[..., 2], x[..., 1], c * x[..., 2] - s * x[..., 0]), axis=-1
    )


class RotatingWing(MountedWing):
    """Rigid heave, exact pitch and small elastic strains in the body frame."""

    def __init__(self, c, solid, basis, beta):
        super().__init__(c, solid, basis, beta)
        heave, arm = self.phi[:2]
        elastic = self.phi[2:]
        self.count = len(elastic)
        # Each row is a vector field in material coordinates. The first two
        # span the rotated heave vector. Rows 2:4 span the rigid pitch arm.
        fields = np.concatenate(
            (
                [heave, generator(heave), arm, generator(arm)],
                elastic,
                generator(elastic),
                generator(generator(elastic)),
            )
        )
        self.fields = fields.reshape(len(fields), -1)
        self.body = slice(4, 4 + self.count)
        self.rate = slice(4 + self.count, 4 + 2 * self.count)
        self.normal = slice(4 + 2 * self.count, 4 + 3 * self.count)
        self._zero = np.zeros_like(heave)
        # A rigid section has user-specified inertia in the support. The
        # volume integral then accounts only for fictitious interior fluid.
        if isinstance(solid, RigidVolume):
            mass = -solid.fluid_inertia if c.displaced_mass else None
        else:
            mass = solid.M
        self.gram = (
            np.zeros((len(fields), len(fields)))
            if mass is None
            else self.fields @ (mass @ self.fields.T)
        )
        self.gram = 0.5 * (self.gram + self.gram.T)
        self.support = self.M[:2, :2] - self.gram[np.ix_([0, 2], [0, 2])]
        # The translating support and any ballast are fixed in the airfoil
        # frame with their mass centers in its mid-plane. Elastic plies, if
        # asymmetric, keep their actual offset from that plane.
        self.j0 = np.zeros((len(fields), len(self.M)))
        self.j0[self.body, 2:] = np.eye(self.count)
        self.j0[2, 1] = 1.0

    def configuration(self, q):
        """Spatial velocity Jacobian, expressed in rotating axes, and inertia."""
        c, s = cos(q[1]), sin(q[1])
        j = self.j0.copy()
        j[:2, 0] = c, -s
        j[self.rate, 1] = q[2:]
        mass = j.T @ self.gram @ j
        mass[0, 0] += self.support[0, 0]
        mass[0, 1] += c * self.support[0, 1]
        mass[1, 0] += c * self.support[1, 0]
        mass[1, 1] += self.support[1, 1]
        return j, mass

    def operators(self, q, v):
        """Return M(q), g(q,v) in M a + g + C v + K q = J(q)ᵀ F."""
        j, mass = self.configuration(q)
        omega = v[1]
        acc = np.zeros(len(j))
        acc[3] = omega**2
        acc[self.rate] = 2 * omega * v[2:]
        acc[self.normal] = omega**2 * q[2:]
        g = j.T @ (self.gram @ acc)
        g[0] -= self.support[0, 1] * sin(q[1]) * omega**2
        return mass, g

    def _load(self, q, projected):
        s = sin(q[1])
        c = cos(q[1])
        f = np.empty_like(q)
        f[0] = projected[0]
        f[1] = (
            c * projected[2]
            + s * projected[3]
            + q[2:] @ (c * projected[self.rate] + s * projected[self.normal])
        )
        f[2:] = (
            projected[self.body]
            + s * projected[self.rate]
            + 2 * sin(0.5 * q[1]) ** 2 * projected[self.normal]
        )
        return f

    def generalized_load(self, state, force):
        return self._load(state.q, self.fields @ force.ravel())

    def elastic(self, state):
        return np.einsum("i,ijk->jk", state.q[2:], self.phi[2:])

    def _state(self, q, v, a):
        heave, arm = self.phi[:2]
        if self.count:
            u0, v0, a0 = np.einsum("ri,ijk->rjk", np.stack((q, v, a))[:, 2:], self.phi[2:])
        else:
            u0 = v0 = a0 = self._zero
        # R r - r = sin(theta) G r + (1-cos(theta)) G² r.
        u = (
            q[0] * heave
            + sin(q[1]) * arm
            + 2 * sin(0.5 * q[1]) ** 2 * generator(arm)
            + rotate(u0, q[1])
        )
        current = arm + generator(u0)
        velocity = v[0] * heave + rotate(v0 + v[1] * current, q[1])
        acceleration = a[0] * heave + rotate(
            a0 + a[1] * current + 2 * v[1] * generator(v0) + v[1] ** 2 * generator(current), q[1]
        )
        return MountState(u, velocity, acceleration, q, v, a)

    def energy(self, state):
        _, mass = self.configuration(state.q)
        return 0.5 * state.qv @ mass @ state.qv, 0.5 * state.q @ self.K @ state.q

    def trial(self, state, force):
        # The structural iteration is nested inside each fluid/solid trial.
        # The implicit Newmark spring and damper remain on the left. Only
        # moving arms and velocity-dependent terms require iteration.
        h = self.dt / 2
        v0 = state.qv + h * state.qa
        q0 = state.q + h * (state.qv + v0)
        projected = self.fields @ force.ravel()
        static = self.K @ q0 + self.C @ v0
        tangent = h * self.C + h * h * self.K
        a = state.qa
        for _ in range(18):
            q, v = q0 + h * h * a, v0 + h * a
            mass, centripetal = self.operators(q, v)
            load = self._load(q, projected)
            effective = mass + tangent
            rhs = load - static - centripetal
            factor = linalg.cho_factor(effective)
            updated = linalg.cho_solve(factor, rhs)
            err = abs(updated - a)
            if np.all(err <= 1.0e-12 * (1 + abs(updated))):
                return self._state(q0 + h * h * updated, v0 + h * updated, updated)
            a = updated
        raise RuntimeError("rotating wing iteration failed, reduce the time step")
