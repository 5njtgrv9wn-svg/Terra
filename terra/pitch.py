"""Finite-angle forced and freely coupled pitch of a 3-D wing.

The independent variable for the structural equation is physical time.
Reference inertia and stiffness are given in convective nondimensional units.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin

import numpy as np
from scipy.signal import find_peaks

from . import refinement
from .coupling import Controls, Coupled, Region
from .mesh import wing
from .mount import RigidVolume
from .output import save_json
from .profile import sharp_skin, wall_archive
from .sharp import LinkBoundary, score_wall, wall_diagnostics
from .wake import Wake
from .wing import (
    WingCase,
    _astra_sources,
    _clearance,
    _flow_slice,
    _probe_indices,
    astra_module,
    wetted_surface,
)


@dataclass(frozen=True)
class Pitch:
    mode: str
    axis_fraction: float = 0.5
    hold_chords: float = 12.0
    inertia: float = 1.55
    stiffness: float = 1.686
    damping: float = 0.0
    amplitude_deg: float = 5.0
    reduced_speed: float = 6.0
    rise_cycles: float = 1.0

    def __post_init__(self):
        if self.mode not in ("forced", "free", "fixed"):
            raise ValueError("choose forced, free or fixed for the pitch mode")
        if not all(np.isfinite(v) for k, v in vars(self).items() if k != "mode"):
            raise ValueError("nonfinite pitch parameters")
        if (
            min(self.hold_chords, self.damping) < 0
            or min(self.inertia, self.stiffness, self.reduced_speed, self.rise_cycles) <= 0
            or not 0 < self.amplitude_deg < 90
            or not 0 <= self.axis_fraction <= 1
        ):
            raise ValueError("invalid pitch parameters")

    def geometry(self, c):
        return wing(
            c.chord_m,
            c.span_m,
            c.alpha_deg,
            c.shape,
            cosine=c.cosine,
            thickness_ratio=c.thickness_ratio,
            axis_fraction=self.axis_fraction,
        )

    def motion(self, local_chords):
        """Angle in radians and two derivatives w.r.t. time in chords."""
        if local_chords <= 0:
            return 0.0, 0.0, 0.0
        ramp = self.rise_cycles * self.reduced_speed
        t = min(1.0, local_chords / ramp)
        # C2 rise. Preserve the exact phase of the prescribed sinusoid.
        e = t**3 * (10 + t * (-15 + 6 * t))
        d = 30 * t**2 * (1 - t) ** 2 / ramp
        dd = 60 * t * (1 - t) * (1 - 2 * t) / ramp**2
        w = 2 * np.pi / self.reduced_speed
        a = np.deg2rad(self.amplitude_deg)
        u, v = a * sin(w * local_chords), a * w * cos(w * local_chords)
        return e * u, e * v + d * u, (dd - e * w**2) * u + 2 * d * v


def pitch_case(params):
    params = dict(params)
    pitch = Pitch(**params.pop("pitch"))
    c = WingCase(material=None, modes=0, zeta_first=0, **params)
    if (
        c.mount is not None
        or c.section_only
        or c.mechanics != "linear"
        or c.enhanced_strain is not None
        or c.gust_amplitude_m_s
        or c.gust_cycles
        or c.checkpoint_every
        or c.gust_frequency_Hz
    ):
        raise ValueError("pitch uses a 3-D rigid wing without gust, elastic modes or restart")
    if c.displaced_mass != (c.wall == "diffuse"):
        raise ValueError("pitch requires displaced_mass for diffuse walls only")
    dtau = c.lattice_speed / c.cells_per_chord
    if pitch.mode == "forced" and min(1, pitch.rise_cycles) * pitch.reduced_speed < 16 * dtau:
        raise ValueError("resolve pitch periods and ramp with at least 16 steps")
    if pitch.mode == "free" and round(pitch.hold_chords / dtau) < max(1, c.ramp_steps):
        raise ValueError("hold the wing at rest until the inlet ramp ends")
    return c, pitch


@dataclass(frozen=True)
class Rotation:
    angle: float
    rate: float
    acceleration: float
    u: np.ndarray
    v: np.ndarray
    a: np.ndarray


class Hinge:
    """Exact rotation about the y axis, with virtual work at the current angle."""

    def __init__(self, c, p, mesh):
        self.solid = mesh
        self.dt = c.dt
        self.axis = p.axis_fraction * c.chord_m
        self.x = mesh.points[:, 0] - self.axis
        self.z = mesh.points[:, 2]
        self.time_unit = c.chord_m / c.speed_m_s
        self.force_unit = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.chord_m * c.span_m
        self.moment_unit = self.force_unit * c.chord_m
        self.dry = p.inertia * self.moment_unit * self.time_unit**2
        self.displaced = 0.0
        if c.displaced_mass:
            mass = RigidVolume(mesh, c.rho_kg_m3).fluid_inertia
            direction = self.state(0, 1, 0).v.ravel()
            self.displaced = float(direction @ (mass @ direction))
        self.inertia = self.dry - self.displaced
        if self.inertia <= 0:
            raise ValueError("nonpositive effective rotary inertia")
        self.stiffness = p.stiffness * self.moment_unit
        self.damping = p.damping * self.moment_unit * self.time_unit

    def state(self, angle, rate, acceleration):
        # cos(a) - 1 from the half-angle identity avoids cancellation near rest.
        delta = -2 * sin(0.5 * angle) ** 2
        s = sin(angle)
        u = np.zeros_like(self.solid.points)
        u[:, 0] = delta * self.x + s * self.z
        u[:, 2] = delta * self.z - s * self.x
        x, z = self.x + u[:, 0], self.z + u[:, 2]
        v, a = np.zeros_like(u), np.zeros_like(u)
        v[:, 0], v[:, 2] = rate * z, -rate * x
        a[:, 0] = acceleration * z - rate**2 * x
        a[:, 2] = -acceleration * x - rate**2 * z
        return Rotation(angle, rate, acceleration, u, v, a)

    def components(self, force):
        # A virtual displacement dtheta maps to (z, 0, -x) dtheta.
        fx, fz = force[:, 0], force[:, 2]
        return float(self.z @ fx - self.x @ fz), float(-self.x @ fx - self.z @ fz)

    def moment(self, force, angle):
        c, s = self.components(force)
        return c * cos(angle) + s * sin(angle)

    def energy(self, state):
        return 0.5 * self.inertia * state.rate**2 + 0.5 * self.stiffness * state.angle**2

    def trial(self, old, force):
        """Implicit average-acceleration step. Re-evaluate the moment arm in Newton."""
        dt = self.dt
        follow = 0.25 * dt**2
        q0 = old.angle + dt * old.rate + follow * old.acceleration
        w0 = old.rate + 0.5 * dt * old.acceleration
        constant = self.stiffness * q0 + self.damping * w0
        tangent = self.inertia + 0.5 * dt * self.damping + follow * self.stiffness
        c, s = self.components(force)
        a = old.acceleration
        for _ in range(12):
            q = q0 + follow * a
            tq = c * cos(q) + s * sin(q)
            residual = tangent * a + constant - tq
            if abs(residual) <= 2e-13 * max(self.moment_unit, abs(tq), abs(constant)):
                return self.state(q, w0 + 0.5 * dt * a, a)
            derivative = tangent + follow * (c * sin(q) - s * cos(q))
            if derivative <= 0 or not np.isfinite(derivative):
                raise RuntimeError("hinge lost a positive tangent, reduce the time step")
            a -= residual / derivative
        raise RuntimeError("hinge Newton iteration failed")


def _average(t, y, a, b):
    """Trapezoid rule on an exact time interval including fractional cells."""
    if a < t[0] - 1e-11 or b > t[-1] + 1e-11 or a >= b:
        raise ValueError("averaging window must lie inside the saved history")
    idx = (t > a) & (t < b)
    x = np.r_[a, t[idx], b]
    v = np.r_[np.interp(a, t, y), y[idx], np.interp(b, t, y)]
    return float((np.diff(x) @ (v[1:] + v[:-1])) / (2 * (b - a)))


def summarize(values, p, hold):
    """Return individual complete periods. No early transient is silently dropped."""
    t, angle, lift, drag, moment, power, raw, energy, work = np.asarray(values).T
    r = dict(motion=p.mode, stationary_chords=float(min(hold, t[-1])))
    if np.any(t <= hold):
        r["release_CM"] = float(moment[t <= hold][-1])
    moving = t > hold
    r["peak_pitch_deg"] = float(np.max(np.abs(angle)))
    r["mean_CL"] = float(lift[len(t) // 2 :].mean())
    r["mean_CD"] = float(drag[len(t) // 2 :].mean())
    if p.mode == "fixed" or not moving.any():
        return r
    if p.mode == "forced":
        period = p.reduced_speed
        n = int(np.floor((t[-1] - hold) / period + 1e-10))
        spans = [(hold + i * period, hold + (i + 1) * period) for i in range(n)]
    else:
        # Locate actual crests, including sub-step offsets from a quadratic fit.
        natural = 2 * np.pi * np.sqrt(p.inertia / p.stiffness)
        peaks = find_peaks(angle, distance=max(1, int(0.42 * natural / (t[1] - t[0]))))[0]
        centers = []
        for k in peaks:
            second = angle[k + 1] + angle[k - 1] - 2 * angle[k]
            if t[k] > hold and second < 0:
                centers.append(
                    t[k] + 0.5 * (t[k + 1] - t[k]) * (angle[k - 1] - angle[k + 1]) / second
                )
        spans = list(zip(centers, centers[1:]))
    cycles = []
    for i, (a, b) in enumerate(spans):
        idx = (t >= a - (t[1] - t[0]) / 2) & (t <= b + (t[1] - t[0]) / 2)
        pitch = angle[idx]
        row = dict(
            cycle=i + 1,
            start_chords=a,
            end_chords=b,
            period_chords=b - a,
            amplitude_deg=np.ptp(pitch) / 2,
            midrange_deg=(pitch.min() + pitch.max()) / 2,
            mean_CL=_average(t, lift, a, b),
            mean_CD=_average(t, drag, a, b),
            mean_CM=_average(t, moment, a, b),
            mean_power=_average(t, power, a, b),
            raw_mean_power=_average(t, raw, a, b),
            work_J=np.interp(b, t, work) - np.interp(a, t, work),
            delta_energy_J=np.interp(b, t, energy) - np.interp(a, t, energy),
        )
        cycles.append(row)
    r["cycles"] = cycles
    ready = cycles if p.mode == "free" else cycles[int(np.ceil(p.rise_cycles)) :]
    if len(ready) >= 3:
        for key in (
            "mean_power",
            "raw_mean_power",
            "amplitude_deg",
            "mean_CL",
            "mean_CD",
            "period_chords",
            "midrange_deg",
            "mean_CM",
        ):
            y = [row[key] for row in ready[-3:]]
            r["last_three_" + key] = np.mean(y)
            r["range_" + key] = [min(y), max(y)]
        if p.mode == "forced":
            low, high = r["range_mean_power"]
            r["power_sign"] = "positive" if low > 0 else "negative" if high < 0 else "mixed"
    return r


def run_pitch(params, run):
    c, p = pitch_case(params)
    mesh = p.geometry(c)
    _clearance(c, mesh)
    area = c.chord_m * c.span_m
    d = Hinge(c, p, mesh)
    # Require a safe swept volume, not just clearance in the initial pose.
    options = c.flow_options
    lo = np.array(options["origin"])[[0, 2]]
    hi = lo + (np.array(options["shape"])[[0, 2]] - 1) * c.dx
    center = np.array([d.axis, 0.0])
    if (
        p.mode != "fixed"
        and np.minimum(center - lo, hi - center).min() < np.hypot(d.x, d.z).max() + 3 * c.dx
    ):
        raise ValueError("increase pitch clearance to contain a complete revolution")
    surface = sharp_skin(mesh, c) if c.wall == "sharp" else wetted_surface(mesh, c.marker_dx * c.dx)
    controls = Controls(**c.controls)
    wake = Wake(c) if c.wake_interval else None
    dtau = c.dt / d.time_unit
    hold = c.steps if p.mode == "fixed" else round(p.hold_chords / dtau)
    state = d.state(0, 0, 0)
    previous = 0.0
    work = loss = 0.0
    system = None
    frames = []
    values = [(0.0,) * 9]
    score = dict(
        max_ratio=0.0,
        max_iterations=0,
        max_energy_error_J=0.0,
        max_lattice_mach=0.0,
        peak_density_departure=0.0,
        max_sgs_ratio=0.0,
        peak_interface_velocity_lattice=0.0,
        max_power_defect_W=0.0,
    )
    sample = set(np.linspace(1, c.steps, min(c.steps, c.snapshots), dtype=int)) | {c.steps}
    astra = astra_module()
    with refinement.flow_class(c, astra)(**options) as flow:
        boundary = LinkBoundary(flow, surface) if c.wall == "sharp" else flow
        probes = _probe_indices(flow, c)
        run.metadata.update(
            astra_sha256=_astra_sources(astra, c),
            astra=flow.config,
            markers=surface.count,
            reynolds=c.speed_m_s * c.chord_m / c.nu_m2_s,
            lattice_dt_s=c.dt,
            probe_xyz_m=flow.origin + probes * c.dx,
            slice_y_m=flow.origin[1] + (flow.shape[1] // 2) * c.dx,
            reference_area_m2=area,
            pitch_axis_x_m=d.axis,
            rotary_inertia_kg_m2=d.dry,
            displaced_inertia_kg_m2=d.displaced,
            effective_inertia_kg_m2=d.inertia,
            stiffness_Nm_rad=d.stiffness,
            damping_Nms_rad=d.damping,
            release_step=hold,
            hold_chords=hold * dtau,
            time_unit_s=d.time_unit,
            moment_unit_Nm=d.moment_unit,
        )
        save_json(run.path / "metadata.json", run.metadata)
        rest = np.zeros_like(surface.reference)
        for i in range(1, c.steps + 1):
            tau = i * dtau
            free = p.mode == "free" and i > hold
            ratio = power_defect = 0.0
            iterations = 0
            old = state
            if free:
                if system is None:
                    old = d.state(0.0, 0.0, previous / d.inertia)
                    system = Coupled(
                        d, old, [Region("air", boundary, surface)], controls=controls, step=i - 1
                    )
                accepted = system.advance()
                state, force = accepted.state, accepted.force
                iterations = len(accepted.history)
                ratio = accepted.history[-1]["ratio"]
                power_defect = accepted.power_defect["air"]
            else:
                if p.mode == "forced" and i > hold:
                    q, w, a = p.motion((i - hold) * dtau)
                    state = d.state(q, w / d.time_unit, a / d.time_unit**2)
                    wall = surface.wall(state.u, state.v)
                    xyz, vel = wall.position, wall.velocity
                else:
                    xyz, vel = surface.reference, rest
                try:
                    # The motion is known. One flow step needs no fixed point.
                    raw = boundary.trial(xyz, vel, surface.area)
                    force = surface.distribute(raw)
                    if not np.isfinite(force).all():
                        raise FloatingPointError("nonfinite pitch reactions")
                    boundary.commit()
                except BaseException:
                    boundary.rollback()
                    raise
            if wake:
                wake.observe(flow)
            diag = flow.diagnostics()
            v = flow.probes(probes)["velocity"]
            torque = d.moment(force, state.angle)
            exterior = torque + d.displaced * state.acceleration
            work += 0.5 * (previous + torque) * (state.angle - old.angle)
            previous = torque
            loss += c.dt * d.damping * (0.5 * (state.rate + old.rate)) ** 2
            energy = d.energy(state)
            defect = energy + loss - work if free else 0.0
            cx, _, cz = force.sum(axis=0) / d.force_unit
            cm = exterior / d.moment_unit
            power = cm * state.rate * d.time_unit
            raw_power = torque / d.moment_unit * state.rate * d.time_unit
            theta = float(np.rad2deg(state.angle))
            values.append((tau, theta, cz, cx, cm, power, raw_power, energy, work))
            score["max_ratio"] = max(ratio, score["max_ratio"])
            score["max_iterations"] = max(iterations, score["max_iterations"])
            score["max_energy_error_J"] = max(abs(defect), score["max_energy_error_J"])
            score["max_power_defect_W"] = max(abs(power_defect), score["max_power_defect_W"])
            score["peak_interface_velocity_lattice"] = max(
                score["peak_interface_velocity_lattice"],
                abs(state.rate) * np.hypot(d.x, d.z).max() * c.dt / c.dx,
            )
            row = dict(
                step=i,
                time_s=flow.time,
                time_chords=tau,
                iterations=iterations,
                ratio=ratio,
                pitch_deg=theta,
                incidence_deg=c.alpha_deg + theta,
                omega_rad_s=state.rate,
                angular_acceleration_rad_s2=state.acceleration,
                CL=cz,
                CD=cx,
                CM=torque / d.moment_unit,
                CM_exterior_estimate=cm,
                torque_Nm=torque,
                power=power,
                raw_power=raw_power,
                kinetic_J=0.5 * d.inertia * state.rate**2,
                elastic_J=0.5 * d.stiffness * state.angle**2,
                work_J=work,
                damping_J=loss,
                energy_error_J=defect if free else None,
                power_defect_W=power_defect if free else None,
                upstream_z_m_s=v[0, 2],
                wake_z_m_s=v[1, 2],
                **wall_diagnostics(diag),
            )
            score_wall(score, row)
            refinement.record(c, flow, row, score)
            run.record(row)
            if i in sample:
                section, extra = _flow_slice(flow, c)
                for k, value in extra.items():
                    score[k] = max(score.get(k, 0.0), value)
                frames.append((i, state.u, force, *section))
        if c.save_volume:
            np.savez_compressed(
                run.path / "flow.npz", origin=flow.origin, dx=flow.dx, **flow.fields()
            )
    if wake:
        wake.write(run.path)
    names = ("step", "u", "force", "vorticity_y", "pressure", "nu_sgs")
    np.savez_compressed(
        run.path / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        node_ids=np.arange(len(mesh.points)),
        **wall_archive(surface),
        **dict(zip(names, zip(*frames))),
    )
    score.update(summarize(values, p, hold * dtau))
    if system is None:
        for key in ("max_ratio", "max_iterations", "max_energy_error_J", "max_power_defect_W"):
            score.pop(key)
    return score
