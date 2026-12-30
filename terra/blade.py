"""Tian et al. (2014), section 4.6. A normal-flow cantilever in 3-D ASTRA."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np

from .blade_beam import (
    BUOYANCY,
    DENSITY,
    LENGTH,
    MASS,
    POISSON,
    REFERENCE_FORCE,
    RHO,
    SPEED,
    THICKNESS,
    WIDTH,
    YOUNG,
    BladeDynamics,
)
from .coupling import Controls, ConvergenceError, Coupled, Region
from .output import save_json, write_vtu
from .sharp import LinkBoundary, Skin, score_wall, wall_diagnostics
from .wing import _astra_sources, astra_module

_PAPER = "https://doi.org/10.1016/j.jcp.2013.10.047"
# CD, downstream shift/b and drop/b of the free-edge centre. Tables 3 and 4.
_NO_GRAVITY = {
    100: (1.02, 2.34, 0.67),
    400: (0.94, 2.34, 0.68),
    800: (0.94, 2.39, 0.71),
    1200: (0.93, 2.41, 0.73),
    1600: (0.94, 2.45, 0.75),
}
_WITH_BUOYANCY = (1.03, 2.12, 0.54)
_CHANNELS = ("CD", "dx_over_b", "drop_over_b")
_MAX_PREDICTION_DX = 1.0e-3
# Distances from the initial midpoint in units of b.
_BOX = {"small": (3, 9, 4, 5.5), "reference": (5, 16, 8, 8.5)}


def _controls():
    return dict(rtol=1e-5, force_atol=1e-9, velocity_atol=1e-8, omega=0.25, max_iter=80)


@dataclass(frozen=True)
class BladeCase:
    reynolds: int = 100
    buoyant: bool = False
    bending: str = "beam"
    order: int = 6
    segments: int = 40
    cells_per_width: int = 8
    box: str = "small"
    lattice_speed: float = 0.04
    offset_dx: tuple = (0.0, 0.0, 0.0)
    geometry: str = "endpoint"
    ramp_steps: int = 1000
    steps: int = 12000
    snapshots: int = 61
    threads: int = 1
    controls: dict = field(default_factory=_controls)

    def __post_init__(self):
        if type(self.reynolds) is not int or self.reynolds not in _NO_GRAVITY:
            raise ValueError("choose a tabulated width Reynolds number")
        if type(self.buoyant) is not bool or (self.buoyant and self.reynolds != 1600):
            raise ValueError("buoyancy is only specified for Re=1600")
        if self.box not in _BOX:
            raise ValueError("choose the small or reference box")
        if self.geometry not in ("endpoint", "predict-on-switch"):
            raise ValueError("geometry must be endpoint or predict-on-switch")
        if (
            any(
                type(n) is not int
                for n in (
                    self.cells_per_width,
                    self.threads,
                    self.ramp_steps,
                    self.steps,
                    self.snapshots,
                )
            )
            or not 4 <= self.cells_per_width <= 128
            or not 1 <= self.threads <= 96
            or not 1 <= self.snapshots <= self.steps
            or not 0 <= self.ramp_steps < 2**31
            or self.steps >= 2**31
            or isinstance(self.lattice_speed, bool)
            or not 0 < self.lattice_speed <= 0.1
        ):
            raise ValueError("check lattice resolution, speed, threads, ramp and run lengths")
        off = np.asarray(self.offset_dx, dtype=float)
        if off.shape != (3,) or not np.all(np.abs(off) <= 0.5):
            raise ValueError("offset_dx must give three shifts within half a cell")
        object.__setattr__(self, "offset_dx", tuple(off))
        if np.prod(self.flow_options["shape"]) > 2**31 - 1:
            raise ValueError("too many grid sites for ASTRA")
        Controls(**self.controls)
        self.dynamics()  # validate geometry and motion space before any flow allocation

    @property
    def dx(self):
        return WIDTH / self.cells_per_width

    @property
    def dt(self):
        return self.lattice_speed * self.dx / SPEED

    @property
    def targets(self):
        ref = _WITH_BUOYANCY if self.buoyant else _NO_GRAVITY[self.reynolds]
        return dict(zip(_CHANNELS, ref))

    def dynamics(self):
        return BladeDynamics(
            self.dt, order=self.order, segments=self.segments, bending=self.bending
        )

    @property
    def flow_options(self):
        a, b, c, d = _BOX[self.box]
        n = self.cells_per_width
        left = WIDTH * np.array([-a, -c, -d])
        origin = left + self.dx * (np.array([0.0, 0.5, 0.5]) + self.offset_dx)
        return dict(
            shape=((a + b) * n + 1, 2 * c * n, round(2 * d * n)),
            dx=self.dx,
            dt=self.dt,
            origin=tuple(origin),
            velocity=(SPEED, 0.0, 0.0),
            rho=RHO,
            nu=SPEED * WIDTH / self.reynolds,
            cs=0.0,
            boundary="radiation",
            collision="recursive",
            ramp_steps=self.ramp_steps,
            threads=self.threads,
        )


def _case(config):
    params = dict(config)
    if params.pop("kind", "blade") != "blade":
        raise ValueError("expected a blade case")
    return BladeCase(**params)


def estimate_blade(config, pilot=None):
    """Base allocation and accepted lattice advances, excluding nonlinear iterations."""
    from .study import _grid_bytes

    c = _case(config)
    shape = c.flow_options["shape"]
    n = int(np.prod(shape))
    window = round(10 * WIDTH / (SPEED * c.dt))
    out = dict(
        kind="blade",
        shape=shape,
        sites=n,
        steps=c.steps,
        lattice_updates=n * c.steps,
        duration_s=c.steps * c.dt,
        width_transits=c.steps * c.lattice_speed / c.cells_per_width,
        dx_m=c.dx,
        dt_s=c.dt,
        native_grid_bytes=_grid_bytes(c),
        thickness_cells=THICKNESS / c.dx,
        reynolds=c.reynolds,
        box=c.box,
        blockage=WIDTH * LENGTH / (shape[1] * shape[2] * c.dx**2),
        molecular_tau=0.5 + 3 * c.lattice_speed * c.cells_per_width / c.reynolds,
        Mach_lattice=np.sqrt(3) * c.lattice_speed,
        wall="sharp",
        geometry=c.geometry,
        segments=c.segments,
        coordinates=c.order,
        bending=c.bending,
        earliest_comparison_step=c.ramp_steps + 2 * window,
        target=c.targets,
        snapshot_slice_bytes=c.snapshots * shape[0] * shape[2] * 17,
    )
    if pilot is not None:
        p = Path(pilot)
        other = _case(json.loads((p / "case.json").read_text(encoding="utf-8")))
        status = json.loads((p / "status.json").read_text(encoding="utf-8"))

        def sizes(arg):
            return {k: v for k, v in asdict(arg).items() if k not in ("steps", "snapshots")}

        if (
            sizes(other) != sizes(c)
            or status["status"] != "complete"
            or status["samples"] != other.steps
            or not 0 < status["elapsed_s"] < np.inf
        ):
            raise ValueError("expected a completed matching blade pilot")
        out.update(
            projected_wall_s=c.steps * status["elapsed_s"] / other.steps,
            timing_note="Scaled from accepted steps. Large motion, iteration counts and storage can change.",
        )
    return out


def compare(c, samples):
    """Compare only when two full post-ramp windows of ten width transits exist."""
    width = round(10 * c.cells_per_width / c.lattice_speed)
    ref = c.targets
    result = dict(
        reference=ref,
        source=_PAPER,
        table=3 if c.buoyant else 4,
        window_steps=width,
        mean_drift_limit=0.01,
        adjacent_means_stable=None,
    )
    data = np.asarray(samples, dtype=float)
    if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
        raise ValueError("expected finite blade history with CD, dx/b and drop/b")
    if len(data) < c.ramp_steps + 2 * width:
        result["reason"] = "insufficient post-ramp history"
        return result
    before = data[-2 * width : -width].mean(axis=0)
    recent = data[-width:]
    mean = recent.mean(axis=0)
    target = np.array(list(ref.values()))
    drift = np.abs(mean - before) / target
    result.update(
        first_step=len(data) - width + 1,
        last_step=len(data),
        previous_mean=dict(zip(_CHANNELS, before)),
        mean=dict(zip(_CHANNELS, mean)),
        relative_error=dict(zip(_CHANNELS, mean / target - 1.0)),
        peak_to_peak=dict(zip(_CHANNELS, np.ptp(recent, axis=0))),
        relative_mean_drift=dict(zip(_CHANNELS, drift)),
        adjacent_means_stable=bool(np.max(drift) < result["mean_drift_limit"]),
    )
    return result


def _prediction(state, dt):
    """Second-order position of a material node, including its centripetal acceleration."""
    return state.u + dt * (state.v + 0.5 * dt * state.a)


class _PredictionError(ValueError):
    def __init__(self, difference, history):
        self.difference, self.history = difference, history
        super().__init__(
            f"blade wall prediction exceeded {_MAX_PREDICTION_DX} lattice spacings "
            f"at converged endpoint ({difference:.8g})"
        )


class _BladeCoupled(Coupled):
    """Accept only a tightly matched geometry on a converged retry.

    The parent advance() still owns validation, rollback and the final commit.
    Inner iterates may temporarily differ more than the final mismatch bound.
    """

    def _iterate(self, ext):
        result = super()._iterate(ext)
        wall = self.regions[0].flow
        if wall.fixed is not None:
            difference = wall.error_dx(result.state.u)
            if not difference <= _MAX_PREDICTION_DX:
                raise _PredictionError(difference, result.history)
        return result


class BladeBoundary(LinkBoundary):
    """Retain the candidate geometry and load diagnostics on a failed step."""

    def __init__(self, flow, skin):
        super().__init__(flow, skin)
        self.skin = skin
        self._validate_shape = _geometry_check(skin)
        self.start()

    def start(self, fixed=None):
        self.fixed = fixed
        if fixed is not None:
            # All four corners of each station lie on the skin.
            self._validate_shape(fixed - self.skin.reference)
        self.positions = deque(maxlen=12)
        self.history = []
        self.refrozen = False
        self.rejected_gap_dx = 0.0

    def validate(self, u):
        # Called by Coupled on each trial and once on the accepted structural
        # endpoint before it is allowed to commit any participant.
        self._validate_shape(u)

    def error_dx(self, u):
        target = self.skin.reference + u[self.skin.ids]
        geometry = self.fixed if self.fixed is not None else self._position
        return float(np.max(np.abs(target - geometry)) / self.flow.dx)

    def trial(self, positions, velocities, areas):
        if self.fixed is not None:
            positions = self.fixed
        force = super().trial(positions, velocities, areas)
        d = self.flow.diagnostics()
        row = {
            k: d[k]
            for k in (
                "solid_sites",
                "covered_sites",
                "uncovered_sites",
                "links",
                "fallback_links",
            )
        }
        if self.history:
            row.update(
                position_change_m=np.max(np.abs(positions - self._position)),
                velocity_change_m_s=np.max(np.abs(velocities - self._velocity)),
                load_change_N=np.max(np.abs(force - self._force)),
            )
        row.update(iteration=len(self.history) + 1, force_N=force.sum(axis=0))
        self.history.append(row)
        self._position = positions.copy()
        self.positions.append(self._position)
        self._velocity = velocities.copy()
        self._force = force.copy()
        return force

    def switching(self):
        """Require recurring changes of sharp-wall topology late in the failed solve."""
        keys = ("solid_sites", "covered_sites", "uncovered_sites", "links", "fallback_links")
        signatures = [tuple(row[k] for k in keys) for row in self.history[-12:]]
        return sum(a != b for a, b in zip(signatures, signatures[1:])) >= 2


def _step(system, body, wall, geometry, path):
    """Attempt the exact equation first. Retry a switched step only after full rollback."""
    if geometry == "predict-on-switch" and not isinstance(system, _BladeCoupled):
        raise TypeError("blade prediction requires the precommit geometry check")
    wall.start()
    try:
        return system.advance(external=body), 0
    except ConvergenceError as exc:
        if geometry != "predict-on-switch" or not wall.switching():
            raise
        discarded = len(exc.history)
        destination = path / f"retry-{exc.step:08d}.json"
        report = dict(step=exc.step, rejected=exc.history, trials=wall.history, retries=[])
        # A second choice if the Taylor surface is too far away. Retain the
        # exact submitted coordinates to keep the same branch at an intersection.
        recent = exc.history[-len(wall.positions) :]
        index = min(range(len(recent)), key=lambda i: recent[i]["regions"]["fluid"]["u_m"])
        closest = wall.positions[index]
        report["closest_trial"] = recent[index]["iteration"]
        save_json(destination, report)
    predicted = wall.skin.reference + _prediction(system.state, system.dt)[wall.skin.ids]
    rejected_gap_dx = 0.0
    for rule, fixed in (("taylor", predicted), ("closest", closest)):
        wall.start(fixed)
        wall.refrozen = rule == "closest"
        wall.rejected_gap_dx = rejected_gap_dx
        try:
            result = system.advance(external=body)
        except _PredictionError as exc:
            rejected_gap_dx = exc.difference
            report["retries"].append(
                dict(
                    rule=rule,
                    status="rejected",
                    gap_dx=exc.difference,
                    residuals=exc.history,
                    trials=wall.history,
                )
            )
            save_json(destination, report)
            if wall.refrozen or np.array_equal(predicted, closest):
                raise
            discarded += len(exc.history)
        else:
            report["retries"].append(
                dict(
                    rule=rule,
                    status="accepted",
                    gap_dx=wall.error_dx(result.state.u),
                    iterations=len(result.history),
                )
            )
            save_json(destination, report)
            return result, discarded


def _geometry_check(mesh):
    """Reject folded or overhanging strips, including predictor geometry, before commit."""

    def validate(u):
        xz = (mesh.points + u).reshape(2, 2, -1, 3)[:, 0, :, ::2]
        across = xz[1] - xz[0]
        along = np.diff(xz, axis=1)
        if np.any(along[..., 1] <= 0):
            raise ValueError("blade study requires a monotone vertical projection")
        for edge in (across[1:], across[:-1]):
            if np.any(edge[:, 0] * along[..., 1] <= edge[:, 1] * along[..., 0]):
                raise ValueError("folded blade surface")

    return validate


def _frame(flow, d, state, force, j, score):
    f = flow.fields()
    mask = flow.solid_mask()
    velocity = f["velocity"]
    peak = np.sqrt(np.einsum("...i,...i->...", velocity, velocity).max(where=~mask, initial=0))
    drho = np.max(np.abs(f["density"] / RHO - 1), where=~mask, initial=0)
    score["max_lattice_mach"] = max(
        score.get("max_lattice_mach", 0.0), np.sqrt(3) * peak * d.dt / flow.dx
    )
    score["peak_density_departure"] = max(score.get("peak_density_departure", 0.0), drho)
    kappa, energies = d.fields(state.q)
    return dict(
        step=flow.step,
        time_s=flow.step * d.dt,
        u=state.u,
        v=state.v,
        a=state.a,
        force=force,
        q=state.q,
        rate=state.rate,
        alpha=state.alpha,
        curvature_per_m=kappa,
        elastic_J=energies,
        pressure_Pa=f["pressure"][:, j].astype("f4"),
        velocity_m_s=velocity[:, j].astype("f4"),
        solid_mask=mask[:, j].copy(),
    )


def _advance(c, run, system, flow, body, j):
    d = system.dynamics
    wall = system.regions[0].flow
    mesh = d.solid
    tip = mesh.nodes("z+")
    centre = np.array([0.0, 0.0, -0.5 * LENGTH])
    targets = set(np.linspace(c.steps, 1, c.snapshots, dtype=int))
    frames, samples = [], []
    last = body
    start_energy = sum(d.energy(system.state))
    work = 0.0
    t0 = perf_counter()
    score = dict(
        trials=0,
        max_iterations=0,
        max_ratio=0.0,
        max_abs_energy_error_J=0.0,
        retried_steps=0,
        refrozen_steps=0,
        max_rejected_gap_dx=0.0,
        discarded_trials=0,
        max_geometry_error_dx=0.0,
    )
    for i in range(1, c.steps + 1):
        old = system.state
        result, rejected = _step(system, body, wall, c.geometry, run.path)
        state = result.state
        fluid = result.force - body
        total = fluid.sum(axis=0)
        offset = mesh.points - centre + state.u
        moment = np.cross(offset, fluid).sum(axis=0)
        x, _, z = state.u[tip].mean(axis=0)
        kinetic, elastic = d.energy(state)
        du = state.u - old.u
        increment = np.sum(0.5 * (last + result.force) * du)
        work += increment
        last = result.force
        diag = flow.diagnostics()
        residual = result.history[-1]
        errors = residual["regions"]["fluid"]
        row = dict(
            step=i,
            time_s=result.time,
            time_widths=result.time * SPEED / WIDTH,
            iterations=len(result.history),
            discarded_trials=rejected,
            predicted_geometry=int(wall.fixed is not None),
            refrozen_geometry=int(wall.refrozen),
            rejected_gap_dx=wall.rejected_gap_dx,
            geometry_error_dx=wall.error_dx(state.u),
            ratio=residual["ratio"],
            omega=residual["omega"],
            residual_m=errors["u_m"],
            residual_m_s=errors["v_m_s"],
            residual_N=errors["f_N"],
            structural_iterations=state.iterations,
            equilibrium_residual_Nm=state.residual_Nm,
            inlet_m_s=diag["inlet_velocity"][0],
            tip_x_m=x,
            tip_z_m=z,
            dx_over_b=x / WIDTH,
            drop_over_b=-z / WIDTH,
            tip_angle_rad=state.q[0],
            drag_N=total[0],
            side_N=total[1],
            vertical_N=total[2],
            CD=total[0] / REFERENCE_FORCE,
            fluid_moment_y_Nm=moment[1],
            root_bending_Nm=d.root_moment(state.q),
            coupling_power_gap_W=result.power_defect["fluid"],
            ib_body_J=diag["ib_body_work"],
            kinetic_J=kinetic,
            elastic_J=elastic,
            work_J=increment,
            buoyancy_work_J=np.sum(body * du),
            energy_error_J=kinetic + elastic - start_energy - work,
            **wall_diagnostics(diag),
        )
        run.record(row)
        samples.append([row[key] for key in _CHANNELS])
        score_wall(score, row)
        score["trials"] += row["iterations"] + rejected
        score["retried_steps"] += row["predicted_geometry"]
        score["refrozen_steps"] += row["refrozen_geometry"]
        score["max_rejected_gap_dx"] = max(score["max_rejected_gap_dx"], row["rejected_gap_dx"])
        score["discarded_trials"] += rejected
        score["max_geometry_error_dx"] = max(
            score["max_geometry_error_dx"], row["geometry_error_dx"]
        )
        score["max_iterations"] = max(score["max_iterations"], row["iterations"])
        score["max_ratio"] = max(score["max_ratio"], row["ratio"])
        score["max_abs_energy_error_J"] = max(
            score["max_abs_energy_error_J"], abs(row["energy_error_J"])
        )
        if i in targets:
            frames.append(_frame(flow, d, state, last, j, score))
    score["coupled_seconds"] = perf_counter() - t0
    score["comparison"] = compare(c, samples)
    np.savez_compressed(
        run.path / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        station_m=d.station * LENGTH,
        body_force_N=body,
        **{name: np.asarray([frame[name] for frame in frames]) for name in frames[0]},
    )
    write_vtu(
        run.path / "last.vtu",
        mesh,
        state.u,
        velocity=state.v,
        force=last,
        kinematics_only=True,
        cell_data={"elastic_J": frames[-1]["elastic_J"]},
    )
    return score


def run_blade(config, run):
    """Advance the actual external flow and a reduced finite-rotation structure together."""
    c = _case(config)
    d = c.dynamics()
    body = d.body_force(c.buoyant)
    skin = Skin(d.solid)
    astra = astra_module()
    opts = c.flow_options
    j = int(np.argmin(abs(opts["origin"][1] + np.arange(opts["shape"][1]) * c.dx)))
    run.metadata.update(
        reference=_PAPER,
        reference_table=3 if c.buoyant else 4,
        target=c.targets,
        astra=opts,
        astra_sha256=_astra_sources(astra),
        wall="sharp",
        geometry=c.geometry,
        retry_error_limit_dx=_MAX_PREDICTION_DX if c.geometry == "predict-on-switch" else None,
        structure="Planar inextensible Kirchhoff strip with rotary inertia",
        bending=c.bending,
        EI_Nm2=d.EI,
        order=c.order,
        segments=c.segments,
        density_kg_m3=DENSITY,
        young_Pa=YOUNG,
        poisson=POISSON,
        length_m=LENGTH,
        width_m=WIDTH,
        thickness_m=THICKNESS,
        dry_mass_kg=MASS,
        net_buoyancy_N=BUOYANCY if c.buoyant else 0.0,
        dry_frequencies_Hz=d.frequencies_Hz,
        drag_reference_N=REFERENCE_FORCE,
        flow_slice_y_m=opts["origin"][1] + j * c.dx,
        flow_extrema_scope="Saved frames, exterior fluid sites only",
    )
    save_json(run.path / "metadata.json", run.metadata)
    with astra.Flow(**opts) as flow:
        wall = BladeBoundary(flow, skin)
        system = _BladeCoupled(
            d,
            d.initial(force=body),
            [Region("fluid", wall, skin)],
            controls=Controls(**c.controls),
            validate_displacement=wall.validate,
        )
        try:
            return _advance(c, run, system, flow, body, j)
        except ConvergenceError as exc:
            save_json(run.path / "failed-wall.json", dict(step=exc.step, trials=wall.history))
            raise
