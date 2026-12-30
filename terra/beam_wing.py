"""Strong coupling of a bending/torsion cantilever and a 3-D ASTRA domain.

The nodal grid describes the wetted geometry. The dry inertias, stiffnesses
and generalized coordinates are the same as for Beam.wing. Hexahedra are
used only for interpolation and integration of displaced fluid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from . import refinement
from .cantilever_flutter import Beam
from .flutter import cantilever_shapes
from .mount import LinearCoordinates, RigidVolume
from .output import save_json
from .profile import sharp_skin
from .wing import WingCase, _advance, _clearance, _couple, _restart, astra_module, wetted_surface


@dataclass(frozen=True)
class _BeamCase(WingCase):
    # Include the physical dry system in the checkpoint signature.
    beam: Beam = None
    modal_damping: float = 0.0
    beam_motion: str = "linear"

    @property
    def generalized_state(self):
        return True


def beam_case(config):
    """Parse without silently accepting options meant for an elastic solid."""
    args = dict(config)
    count = args.pop("beam_shapes", 4)
    damping = args.pop("modal_damping", 0.0)
    params = args.pop("beam")
    if not isinstance(params, dict) or type(count) is not int or not 1 <= count <= 6:
        raise ValueError("supply beam parameters and 1..6 shapes per family")
    if not 0 <= damping < 1:
        raise ValueError("modal_damping must be a fraction in [0,1)")
    beam = Beam(span=args["span_m"], chord=args["chord_m"], **params)
    c = _BeamCase(
        **args, material=None, modes=2 * count, zeta_first=0.0, beam=beam, modal_damping=damping
    )
    if (
        c.mount is not None
        or c.alpha_deg
        or c.mechanics != "linear"
        or c.enhanced_strain is not None
        or c.pockets
        or c.shape[1] < 2 * count
    ):
        raise ValueError(
            "beam-wing requires a zero-incidence equivalent cantilever with at least two span "
            "panels per shape, no spring mount, enhanced strain or pockets"
        )
    if c.beam_motion not in ("linear", "rotating"):
        raise ValueError("beam_motion must be linear or rotating")
    if c.beam_motion == "rotating" and (c.outer_time_scheme != "endpoint" or beam.compression_g):
        raise ValueError("rotating beam requires endpoint loads with no axial compression")
    return c, beam, count, damping


def _stations(y, beam, count):
    """Fields at y in metres, h positive down, torsion positive nose-up."""
    s = np.asarray(y) / beam.span
    h, theta, d2, d1 = cantilever_shapes(s, count, beam.span)
    # Integrate d²h/dy² from the root, where both h and dh/dy vanish.
    t, w = np.polynomial.legendre.leggauss(24)
    q = s[:, None] * (t + 1) / 2
    curvature = cantilever_shapes(q.ravel(), count, beam.span)[2].reshape(len(s), -1, count)
    slope = np.einsum("ijk,j,i->ik", curvature, w, y) / 2
    h[s == 0] = 0.0
    b = 0.5 * beam.chord
    return b * h, theta, b * slope, b * d2, d1


class BeamDynamics(LinearCoordinates):
    """Equivalent dry beam coupled through the virtual motion of each wet node."""

    def __init__(self, c, mesh, beam, count, damping):
        self.solid = volume = RigidVolume(mesh, c.rho_kg_m3)
        self.dt, self.count, self.beam = c.dt, count, beam
        self.y, j = np.unique(mesh.points[:, 1], return_inverse=True)
        self.h, self.theta, self.slope, self.curvature, self.twist_rate = _stations(
            self.y, beam, count
        )
        x, _, z = mesh.points.T
        self.phi = np.zeros((2 * count, len(x), 3))
        self.phi[:, :, 0] = z * self.theta[j].T
        self.phi[:count, :, 1] = z * self.slope[j].T
        self.phi[:, :, 2] = -self.h[j].T - (x - beam.axis) * self.theta[j].T
        self._phi = self.phi.reshape(2 * count, -1)
        section = beam.strips(count=count, rho=c.rho_kg_m3, damping=damping)
        # Strips.M also includes potential-flow added mass. ASTRA supplies
        # the actual unsteady pressure and shear in the coupled problem.
        self.dry_M, self.K, self.C = section.dry_M, section.K, section.C
        self.M_displaced = np.zeros_like(self.dry_M)
        if c.displaced_mass:
            m = self._phi @ (volume.fluid_inertia @ self._phi.T)
            self.M_displaced = 0.5 * (m + m.T)
        self.M = self.dry_M - self.M_displaced
        if linalg.eigvalsh(self.M).min() <= 0:
            raise ValueError("nonpositive beam inertia after displaced-fluid correction")
        w2, modes = linalg.eigh(self.K, self.dry_M)
        self.shapes = (modes.T @ self._phi).reshape(self.phi.shape)
        if w2.min() <= 0:
            raise ValueError("beam unstable under axial load")
        self.frequencies = np.sqrt(w2) / (2 * np.pi)
        self._factor()

    def generalized_load(self, state, force):
        """Nodal force projected by the current virtual displacement."""
        return np.einsum("ijk,jk->i", self.phi, force)

    def axis_z(self, q):
        return -self.h @ q

    def max_rotation(self, q):
        return np.max(np.hypot(self.slope @ q[: self.count], self.theta @ q))

    def sections(self, q):
        k = self.count
        return (
            self.beam.EI * (self.curvature @ q[..., :k].T),
            self.beam.GJ * (self.twist_rate @ q[..., k:].T),
        )


class BeamRecorder:
    """Generalized load and dry section resultants at accepted states only."""

    def __init__(self, c, system, last):
        self.dyn = dyn = system.dynamics
        self.start = system.step
        self.dt, self.impulse = c.dt, c.outer_time_scheme == "impulse"
        self.q, self.qv, self.qa, self.Q = np.zeros((4, c.steps - self.start + 1, 2 * dyn.count))
        s = system.state
        self.q[0], self.qv[0], self.qa[0] = s.q, s.qv, s.qa
        self.Q[0] = dyn.generalized_load(s, last)
        self.rotating = c.beam_motion == "rotating"
        self.last = last

    def observe(self, result, old, row, score):
        d, i = self.dyn, result.step - self.start
        q = result.state.q
        self.q[i], self.qv[i], self.qa[i] = q, result.state.qv, result.state.qa
        self.Q[i] = d.generalized_load(result.state, result.force)
        drive = self.Q[i] if self.impulse else 0.5 * (self.Q[i - 1] + self.Q[i])
        work = drive * (q - old.q)
        bending, torque = d.sections(q)
        if self.rotating:
            # Twist around the deformed tangent differs from the chord's
            # projection onto the laboratory x-z plane.
            row["twist_deg"] = np.rad2deg(d.angles(q)[1][-1])
            jac = d.min_section_jacobian(q)
            row["min_section_jacobian"] = jac
            score["min_section_jacobian"] = min(jac, score.get("min_section_jacobian", 1.0))
            audit = d.work_diagnostic(old, result.state, self.last, result.force)
            row["inertia_gap_J"] = audit["inertia_gap_J"]
            row["residual_work_J"] = audit["residual_work_J"]
            self.last = result.force
            power = self.Q[i] @ result.state.qv - np.sum(result.force * result.state.v)
            row["generalized_power_gap_W"] = power
            score["peak_generalized_power_gap_W"] = max(
                abs(power), score.get("peak_generalized_power_gap_W", 0.0)
            )
        row.update(
            tip_axis_z_m=d.axis_z(q)[-1],
            clamp_flexure_Nm=bending[0],
            clamp_torsion_Nm=torque[0],
            max_rotation_rad=d.max_rotation(q),
            bending_work_J=work[: d.count].sum(),
            torsion_work_J=work[d.count :].sum(),
            work_projection_error_J=work.sum() - row["work_J"],
        )
        for key in (
            "clamp_flexure_Nm",
            "clamp_torsion_Nm",
            "max_rotation_rad",
            "work_projection_error_J",
        ):
            name = key if key.startswith("max_") else "peak_" + key
            score[name] = max(score.get(name, 0.0), abs(row[key]))

    def write(self, path):
        d = self.dyn
        with np.load(path / "fields.npz") as frames:
            steps = frames["step"]
        bending, torque = d.sections(self.q[steps - self.start])
        np.savez_compressed(
            path / "coordinates.npz",
            t=self.dt * (self.start + np.arange(len(self.q))),
            q=self.q,
            qv=self.qv,
            qa=self.qa,
            Q=self.Q,
            dry_M=d.dry_M,
            M_displaced=d.M_displaced,
            K=d.K,
            C=d.C,
            phi=d.phi,
            y=d.y,
            step=steps,
            bending_Nm=bending.T,
            torsion_Nm=torque.T,
        )


def run_beam_wing(config, run, *, restart=None):
    c, beam, count, damping = beam_case(config)
    mesh = c.structural_geometry
    _clearance(c, mesh)
    if c.beam_motion == "rotating":
        from .beam_rotation import RotatingBeam

        dyn = RotatingBeam(c, mesh, beam, count, damping)
    else:
        dyn = BeamDynamics(c, mesh, beam, count, damping)
    surface = sharp_skin(mesh, c) if c.wall == "sharp" else wetted_surface(mesh, c.marker_dx * c.dx)
    astra = astra_module()
    flow_class = refinement.flow_class(c, astra)
    if restart is None:
        flow = flow_class(**c.flow_options)
        state, last, preceding = dyn.initial(), np.zeros_like(mesh.points), None
    else:
        flow, state, last, _, preceding = _restart(restart, c, dyn.solid, flow_class)
    with flow:
        system = _couple(c, run, astra, dyn, flow, mesh, surface, state, last, preceding=preceding)
        recorder = BeamRecorder(c, system, last)
        np.savez_compressed(run.path / "modes.npz", frequency=dyn.frequencies, shapes=dyn.shapes)
        run.metadata.update(
            material={
                "name": "Equivalent cantilever",
                "condition": "Prescribed section properties",
            },
            mechanics="beam-rotating" if c.beam_motion == "rotating" else "beam",
            beam_motion=c.beam_motion,
            coordinate_matrices_at="reference",
            beam=beam,
            beam_shapes=count,
            modal_damping=damping,
            markers=surface.count,
            structural_mass_kg=beam.span * beam.line_mass,
            frequencies_Hz=dyn.frequencies,
            dry_clamped_first_Hz=dyn.frequencies[0],
        )
        save_json(run.path / "metadata.json", run.metadata)
        score = _advance(c, run, mesh, surface, flow, system, last, recorder=recorder)
        recorder.write(run.path)
    return score
