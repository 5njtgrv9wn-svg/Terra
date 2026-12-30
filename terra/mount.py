"""Two compliant support coordinates plus clamped elastic normal modes.

This is a small-disturbance experiment. The moving support carries external
ballast, stiffness and damping. It does not prescribe the wing motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import linalg, sparse

from .flutter import Strips
from .solid import State


@dataclass(frozen=True)
class Mount:
    x_ea: float  # elastic axis as fraction of chord from LE
    x_cg: float  # combined mass centre, same convention
    radius_b: float  # combined radius about elastic axis / semichord
    mass_ratio: float  # dry mass / (rho_air pi b^2 span)
    plunge_Hz: float  # uncoupled spring frequency
    pitch_Hz: float
    damping: float = 0.0
    plunge_damping: Optional[float] = None
    pitch_damping: Optional[float] = None
    mass_reference: str = "current"

    @property
    def damping_ratios(self):
        if self.plunge_damping is None:
            return np.array([self.damping, self.damping])
        return np.array([self.plunge_damping, self.pitch_damping])

    def __post_init__(self):
        if self.mass_reference not in ("current", "uncut"):
            raise ValueError("mount mass_reference must be current or uncut")
        if (self.plunge_damping is None) != (self.pitch_damping is None) or (
            self.plunge_damping is not None and self.damping != 0.0
        ):
            raise ValueError("choose common damping or specify both separate damping ratios")
        if not np.all((self.damping_ratios >= 0) & (self.damping_ratios < 1)):
            raise ValueError("damping ratios must be in [0,1)")
        vals = (self.radius_b, self.mass_ratio, self.plunge_Hz, self.pitch_Hz)
        if (
            not np.isfinite(vals).all()
            or min(vals) <= 0
            or not 0 < self.x_ea < 1
            or not 0 < self.x_cg < 1
            or not 0 <= self.damping < 1
        ):
            raise ValueError("invalid two-spring support")


@dataclass(frozen=True)
class MountState(State):
    # Generalized coordinates retained verbatim for repeated and restarted trials.
    q: np.ndarray
    qv: np.ndarray
    qa: np.ndarray


class RigidVolume:
    """Geometry and the inertia of the fluid volume enclosed in a rigid wing.

    The spring apparatus specifies the two dry inertias and static unbalance.
    No elastic modulus, clamped basis or fictitious solid density is required.
    """

    enhanced = False
    orientations = None
    materials = ()

    def __init__(self, mesh, rho):
        from .solid_hex import _DN, _check_geometry, _consistent_mass

        self.points, self.cells = mesh.points, mesh.cells
        x = self.points[self.cells]
        x -= x.mean(axis=1, keepdims=True)
        _, samples = _check_geometry(x, 0, all_determinants=True)
        det = np.linalg.det(x.swapaxes(-1, -2)[:, None] @ _DN)
        self.volumes = det.sum(axis=1)
        element = rho * _consistent_mass(x, det, samples)
        rows = np.repeat(self.cells, 8, axis=1)
        cols = np.tile(self.cells, (1, 8))
        mass = sparse.coo_matrix(
            (element.ravel(), (rows.ravel(), cols.ravel())),
            shape=(len(self.points), len(self.points)),
        ).tocsr()
        self.fluid_inertia = sparse.kron(mass, sparse.eye(3), format="csr")

    def modes(self, count):
        if count:
            raise ValueError("a rigid section has no clamped modes")
        return np.empty(0), np.empty((0, len(self.points), 3))


def _rigid_fields(points, b, axis):
    """Nodal virtual displacements per unit plunge/b and radian of pitch."""
    fields = np.empty((2, len(points), 3))
    fields[0] = [0.0, 0.0, -b]
    fields[1] = np.cross([0.0, 1.0, 0.0], points - [2 * b * axis, 0.0, 0.0])
    return fields


def _uncut_inertia(c, b, axis):
    """Project the physical reference wing, preserving permanent chambers."""
    from .layup import clamped_wing
    from .pockets import carve

    mesh = carve(c, c.structural_geometry)
    full = clamped_wing(c, mesh)
    phi = _rigid_fields(mesh.points, b, axis).reshape(2, -1)
    mass = phi @ (full.M @ phi.T)
    return 0.5 * (mass + mass.T)


class LinearCoordinates:
    """Trapezoidal step and virtual-work projection on a fixed nodal basis."""

    def _factor(self):
        h = 0.5 * self.dt
        self.factor = linalg.cho_factor(self.M + h * self.C + h * h * self.K)

    def _state(self, q, v, a):
        u0, v0, a0 = [np.einsum("i,ijk->jk", z, self.phi) for z in (q, v, a)]
        return MountState(u0, v0, a0, q, v, a)

    def initial(self):
        return self._state(*(np.zeros(len(self.M)) for _ in range(3)))

    def trial(self, state, force):
        h = self.dt * 0.5
        v = state.qv + h * state.qa
        q = state.q + h * (state.qv + v)
        f = np.einsum("ij,j->i", self._phi, force.ravel())
        a = linalg.cho_solve(self.factor, f - self.K @ q - self.C @ v)
        return self._state(q + h * h * a, v + h * a, a)

    def trial_interval(self, state, force, interval_change):
        """Replace the start load carried by the linear generalized coordinates."""
        change = np.einsum("ij,j->i", self._phi, interval_change.ravel())
        correction = linalg.solve(self.M, change, assume_a="pos")
        return self.trial(self._state(state.q, state.qv, state.qa + correction), force)

    def energy(self, state):
        return 0.5 * state.qv @ self.M @ state.qv, 0.5 * state.q @ self.K @ state.q

    def dissipation(self, old, new):
        v = 0.5 * (old.qv + new.qv)
        return self.dt * v @ self.C @ v


class MountedWing(LinearCoordinates):
    """Variational rigid-support plus elastic modal subspace with consistent cross inertia."""

    def __init__(self, c, solid, basis, beta):
        if c.alpha_deg != 0:
            raise ValueError("support perturbations require a zero-incidence reference")
        self.mount = m = Mount(**c.mount)
        self.solid, self.dt = solid, c.dt
        self.b = b = c.chord_m / 2
        freq, shapes = basis
        if len(freq) != c.modes or (not len(freq) and not isinstance(solid, RigidVolume)):
            raise ValueError("choose the clamped modes or supply a rigid volume")
        if shapes.shape != (len(freq), len(solid.points), 3):
            raise ValueError("invalid clamped basis")
        # Positive h is down and positive pitch rotates nose up around y.
        self.phi = np.empty((len(freq) + 2, len(solid.points), 3))
        self.phi[:2] = _rigid_fields(solid.points, b, m.x_ea)
        self.phi[2:] = shapes
        self._phi = self.phi.reshape(len(self.phi), -1)
        self.dry_mass_kg = m.mass_ratio * np.pi * c.rho_kg_m3 * b * b * c.span_m
        x_alpha = (m.x_cg - m.x_ea) * 2
        dry = self.dry_mass_kg * b * b * np.array([[1.0, x_alpha], [x_alpha, m.radius_b**2]])
        if isinstance(solid, RigidVolume):
            if m.mass_reference != "current":
                raise ValueError("uncut mass reference requires elastic wing material")
            self.dry_M = dry
            self.M = dry.copy()
            if c.displaced_mass:
                self.M -= self._phi @ (solid.fluid_inertia @ self._phi.T)
            self.ballast_kg = None
            self.effective_solid_mass_kg = self.M[0, 0] / b**2
        else:
            self.M = self._phi @ (solid.M @ self._phi.T)
            self.M = 0.5 * (self.M + self.M.T)
            self.effective_solid_mass_kg = self.M[0, 0] / b**2
            if c.displaced_mass:
                # Restore physical mass on each retained cell. A scalar density
                # multiplier is insufficient for multiple materials.
                one = np.ones(len(solid.cells))
                physical = solid.scaled(one, one)
                dry_projected = self._phi @ (physical.M @ self._phi.T)
                self.dry_M = 0.5 * (dry_projected + dry_projected.T)
            else:
                self.dry_M = self.M.copy()
            # Hold the fixture inertia, springs and dashpots fixed if the
            # input parameters describe the uncut specimen. The new dry
            # mass and first and second moments then reflect the actual cut.
            reference = (
                _uncut_inertia(c, b, m.x_ea) if m.mass_reference == "uncut" else self.dry_M[:2, :2]
            )
            ballast = dry - reference
            if np.min(np.linalg.eigvalsh(ballast)) < -1.0e-12 * dry[0, 0]:
                raise ValueError("requested support inertia would need negative ballast")
            self.ballast_kg = float(ballast[0, 0] / b**2)
            self.M[:2, :2] += ballast
            self.dry_M[:2, :2] += ballast
            if m.mass_reference == "uncut":
                self.dry_mass_kg = float(self.dry_M[0, 0] / b**2)
        if np.min(np.linalg.eigvalsh(self.M)) <= 0:
            raise ValueError("nonpositive mounted inertia, check mass, CG and radius")
        w = 2 * np.pi * np.array([m.plunge_Hz, m.pitch_Hz])
        self.K = np.diag(np.r_[w * w * np.diag(dry), (2 * np.pi * freq) ** 2])
        self.C = np.diag(
            np.r_[2 * m.damping_ratios * w * np.diag(dry), beta * (2 * np.pi * freq) ** 2]
        )
        self.frequencies = np.sqrt(linalg.eigvalsh(self.K, self.dry_M)) / (2 * np.pi)
        self._factor()

    def rig_properties(self):
        """Realized dry support properties in the same conventions as Mount."""
        d = self.dry_M[:2, :2]
        w = np.sqrt(np.diag(self.K[:2, :2]) / np.diag(d))
        return dict(
            mass_reference=self.mount.mass_reference,
            mass_kg=self.dry_mass_kg,
            x_ea=self.mount.x_ea,
            x_cg=self.mount.x_ea + 0.5 * d[0, 1] / d[0, 0],
            radius_b=np.sqrt(d[1, 1] / d[0, 0]),
            uncoupled_Hz=w / (2 * np.pi),
            damping_ratios=np.diag(self.C[:2, :2]) / (2 * w * np.diag(d)),
            plunge_stiffness_N_m=self.K[0, 0] / self.b**2,
            pitch_stiffness_Nm_rad=self.K[1, 1],
            plunge_damping_Ns_m=self.C[0, 0] / self.b**2,
            pitch_damping_Nms_rad=self.C[1, 1],
        )

    def strips(self, mesh, rho):
        """Thin-airfoil estimate on the same support and dry elastic trial basis."""
        # The through-thickness averages use the wet edges alone. Absent
        # internal node IDs must never index the last node via NumPy -1.
        idx = mesh.indices[[0, -1], :, :]
        if np.min(idx) < 0:
            raise ValueError("the leading and trailing edge nodes must be retained")
        z = self.phi[:, idx, 2].mean(axis=-1)
        xyz = mesh.points[idx].mean(axis=2)
        x0, x1 = xyz[0, :, 0], xyz[-1, :, 0]
        pitch = (z[:, 0, :] - z[:, -1, :]) / (x1 - x0)
        plunge = (-z[:, 0, :] - (x0 - 2 * self.b * self.mount.x_ea) * pitch) / self.b
        dy = np.diff(xyz[0, :, 1])
        w = 0.5 * (np.r_[0.0, dy] + np.r_[dy, 0.0])
        return Strips(
            b=self.b,
            a=2 * self.mount.x_ea - 1,
            rho=rho,
            M=self.dry_M,
            K=self.K,
            C=self.C,
            H=plunge.T,
            P=pitch.T,
            weights=w,
        )
