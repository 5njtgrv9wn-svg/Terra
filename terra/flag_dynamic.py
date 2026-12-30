"""Unsteady Turek–Hron FSI2 with ASTRA and finite-deformation dynamics.

All accepted samples are retained. See docs/flag-dynamic.md for the force
convention and predeclared comparison criteria.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .coupling import Controls, Coupled, Region
from .flag import Flag, body
from .flag_compare import SIGNALS, comparison
from .flag_plane import LayerNewmark
from .interface import FlowAdapter, vectors
from .materials import Material
from .output import save_json, sha256
from .solid import Solid, State
from .wing import _astra_sources, astra_module


def _controls():
    return dict(rtol=1e-5, displacement_atol=1e-11, velocity_atol=1e-8, force_atol=1e-8, omega=0.85)


@dataclass(frozen=True)
class DynamicFlag:
    cells_per_diameter: int = 20
    elements: tuple = (112, 6)
    lattice_speed: float = 0.04
    duration_s: float = 35.0
    modes: int = 8
    enrich: int = 3
    threads: int = 1
    ib_iterations: int = 6
    displaced_mass: bool = True
    correct_pressure: bool = True
    snapshots: int = 41
    snapshot_window_s: float = 1.2
    checkpoint_s: float = 2.0
    controls: dict = field(default_factory=_controls)

    def __post_init__(self):
        # Reuse the common shape, gridding and quadrature checks.
        _ = self.geometry
        if (
            any(type(v) is not int for v in (self.snapshots, self.enrich, self.modes))
            or not 0 <= self.enrich <= self.modes
            or self.modes < 1
            or self.snapshots < 1
            or not 0 < self.duration_s < np.inf
            or self.duration_s < self.dt
            or not 0 < self.snapshot_window_s < np.inf
            or not 0 <= self.checkpoint_s < np.inf
            or type(self.displaced_mass) is not bool
        ):
            raise ValueError("invalid dynamic flag basis, mass correction or sampling controls")
        Controls(**self.controls)

    @property
    def geometry(self):
        return Flag(
            elements=self.elements,
            cells_per_diameter=self.cells_per_diameter,
            lattice_speed=self.lattice_speed,
            threads=self.threads,
            ib_iterations=self.ib_iterations,
            correct_pressure=self.correct_pressure,
        )

    @property
    def dx(self):
        return 0.1 / self.cells_per_diameter

    @property
    def dt(self):
        return self.dx * self.lattice_speed  # bulk speed 1 m/s

    @property
    def steps(self):
        return round(self.duration_s / self.dt)

    @property
    def flow_options(self):
        return dict(
            self.geometry.options,
            velocity=(1.0, 0.0, 0.0),
            dt=self.dt,
            ramp_steps=round(2.0 / self.dt),
            gust_amplitude=0.0,
            gust_frequency=0.0,
            gust_cycles=0,
            collision="regularized",
        )


def _model(c):
    mesh, reference, beam, cyl, cyl_area = body(c.geometry)
    material = Material.isotropic(1.4e6, 0.4, 10000.0, name="Turek–Hron FSI2")
    solid = Solid(mesh.points, mesh.cells, material, reference.fixed, enhanced=False)
    # Integral of rho_f N_i over the undeformed beam. Only the clamped
    # cylinder is stationary. Store the vector before reducing the mass.
    displaced = np.asarray(solid.M.sum(axis=1)).ravel()[::3] * 0.1
    if c.displaced_mass:
        one = np.ones(len(mesh.cells))
        solid = solid.scaled(one, 0.9 * one)
    return mesh, solid, displaced, beam, cyl, cyl_area


class _Channel(FlowAdapter):
    """One transactional flow with a moving beam and a stationary cylinder.

    Only the exposed beam carries virtual work. The fluid sees the entire
    obstacle at every trial, including at the initial step of a restart.
    """

    def __init__(self, flow, beam, cyl, cyl_area):
        self.flow, self.beam = flow, beam
        self.H, self.points, self.count = beam.H, beam.points, beam.count
        self.position = np.vstack((np.empty((self.count, 3)), cyl))
        self.velocity = np.zeros_like(self.position)
        self.area = np.r_[np.empty(self.count), cyl_area]
        self.interior_pressure = 0.0

    @property
    def step(self):
        return self.flow.step

    @property
    def dt(self):
        return self.flow.dt

    def wall(self, u, v):
        wall = self.beam.wall(u, v)
        self.normal = wall.normal
        return wall

    def trial(self, positions, velocities, areas):
        n = self.count
        self.position[:n] = positions
        self.velocity[:n] = velocities
        self.area[:n] = areas
        raw = self.flow.trial(self.position, self.velocity, self.area)
        # The interior pressure contributes +p*n to the reaction on an
        # open skin. Its integral on the complete obstacle cancels.
        return raw[:n] - (self.interior_pressure * areas)[:, None] * self.normal

    def distribute(self, force):
        return self.beam.distribute(force)

    def rollback(self):
        self.flow.rollback()

    def commit(self):
        self.flow.commit()


def _probe_indices(c):
    nx, _, nz = c.flow_options["shape"]
    i, k = np.indices((nx, nz))
    disk = (i * c.dx - 0.2) ** 2 + ((k + 0.5) * c.dx - 0.2) ** 2 < 0.02**2
    x = np.r_[i[0], i[-1], i[disk]]
    z = np.r_[k[0], k[-1], k[disk]]
    return np.column_stack((x, np.zeros_like(x), z))


def _sample(flow, indices):
    data = flow.probes(indices)
    n = 2 * flow.shape[2]
    density = data["density"][:n].reshape(2, -1)
    ux = data["velocity"][:n, 0].reshape(2, -1)
    p = data["pressure"][n:]
    mass = (density * ux).mean(axis=1) / 1000.0
    return float(np.mean(p)), float(np.ptp(p)), float(mass[1] - mass[0]), (ux[1] - ux[0]).mean()


def _signature(c, solid):
    conf = asdict(c)
    for key in ("duration_s", "threads", "snapshots", "snapshot_window_s", "checkpoint_s"):
        del conf[key]
    conf.update(
        scheme="fsi2-v1",
        material=solid.materials[0].as_dict(),
        geometry=hashlib.sha256(solid.points.tobytes() + solid.cells.tobytes()).hexdigest(),
    )
    return json.loads(json.dumps(conf, allow_nan=False))


@dataclass
class _History:
    basis: tuple
    samples: np.ndarray
    force: np.ndarray
    pressure: float = 0.0
    previous: float = 0.0
    work: float = 0.0

    def update(self, step, row, force, pressure, work):
        self.samples[step - 1] = [row[key] for key in SIGNALS]
        self.force, self.work = force, work
        self.previous, self.pressure = self.pressure, pressure


def _checkpoint(path, c, system, flow, history):
    root = path / "restart"
    root.mkdir(exist_ok=True)
    step = system.step
    fluid, structure = (root / f"{step:09d}-{part}.npz" for part in ("fluid", "solid"))
    flow.save(fluid)
    s = system.state
    np.savez(
        structure,
        step=step,
        u=s.u,
        v=s.v,
        a=s.a,
        force=history.force,
        pressure=history.pressure,
        previous=history.previous,
        work=history.work,
        freq=history.basis[0],
        shapes=history.basis[1],
        samples=history.samples[:step],
    )
    manifest = dict(
        step=step,
        signature=_signature(c, system.dynamics.solid),
        sha256={p.name: sha256(p) for p in (fluid, structure)},
    )
    save_json(root / "index.json", manifest)
    for p in root.glob("?????????-*.npz"):
        if p.name not in manifest["sha256"] and p.name[:9].isdigit():
            p.unlink()


def _start(root, c, solid, Flow):
    samples = np.empty((c.steps, len(SIGNALS)))
    if root is None:
        zero = np.zeros_like(solid.points)
        history = _History(solid.modes(c.modes), samples, zero)
        return Flow(**c.flow_options), State(zero, zero, zero), history
    root = Path(root)
    manifest = json.loads((root / "index.json").read_text())
    step = manifest["step"]
    if (
        type(step) is not int
        or not 0 < step < c.steps
        or manifest["signature"] != _signature(c, solid)
    ):
        raise ValueError("incompatible FSI2 restart configuration or horizon")
    fluid, structure = (root / f"{step:09d}-{part}.npz" for part in ("fluid", "solid"))
    for p in (fluid, structure):
        if sha256(p) != manifest["sha256"][p.name]:
            raise ValueError(f"checkpoint hash mismatch for {p.name}")
    with np.load(structure, allow_pickle=False) as data:
        if data["step"].item() != step or data["samples"].shape != samples[:step].shape:
            raise ValueError("structural clock or history mismatch")
        s = State(*(vectors(data[k], len(solid.points), k) for k in ("u", "v", "a")))
        samples[:step] = data["samples"]
        history = _History(
            (data["freq"], data["shapes"]),
            samples,
            vectors(data["force"], len(solid.points), "force"),
            data["pressure"].item(),
            data["previous"].item(),
            data["work"].item(),
        )
    flow = Flow.load(fluid, threads=c.threads)
    if flow.step != step or asdict(flow.config) != c.flow_options:
        flow.close()
        raise ValueError("fluid configuration or clock mismatch")
    return flow, s, history


def _snapshot(flow, state, beam, force):
    data = flow.fields()
    return dict(
        step=flow.step,
        time_s=flow.time,
        u=state.u,
        v=state.v,
        a=state.a,
        force=force,
        surface=beam.H @ (beam.points + state.u),
        pressure=data["pressure"][:, 0],
        velocity=data["velocity"][:, 0],
        density=data["density"][:, 0],
    )


def _observe(c, old, accepted, flow, channel, dyn, history, tip, displaced, probes):
    state = accepted.state
    stats = flow.diagnostics()
    raw = np.asarray(stats["force"]) / c.dx
    inertia = displaced @ state.a / c.dx
    total = raw + inertia if c.displaced_mass else raw
    tx, _, tz = state.u[tip].mean(axis=0)
    pressure, spread, mass, flux = _sample(flow, probes)
    kinetic, stored = dyn.energy(state)
    work = history.work + 0.5 * np.sum((accepted.force + history.force) * (state.u - old.u))
    last = accepted.history[-1]
    error = last["regions"]["channel"]
    row = dict(
        step=accepted.step,
        time_s=accepted.time,
        tip_x_m=tx,
        tip_z_m=tz,
        drag_N_m=total[0],
        lift_N_m=total[2],
        raw_drag_N_m=raw[0],
        raw_lift_N_m=raw[2],
        displaced_x_N_m=inertia[0],
        displaced_z_N_m=inertia[2],
        iterations=len(accepted.history),
        ratio=last["ratio"],
        residual_u_m=error["u_m"],
        residual_v_m_s=error["v_m_s"],
        residual_f_N=error["f_N"],
        power_defect_W=accepted.power_defect["channel"],
        slip_rms_m_s=stats["slip_rms"],
        slip_max_m_s=stats["slip_max"],
        mass_flux_imbalance=mass,
        flux_imbalance=flux,
        interior_pressure_Pa=pressure,
        interior_pressure_range_Pa=spread,
        pressure_correction_Pa=channel.interior_pressure,
        kinetic_J=kinetic,
        elastic_J=stored,
        work_J=work,
        energy_error_J=kinetic + stored - work,
    )
    history.update(accepted.step, row, accepted.force, pressure, work)
    return row


def run_flag_dynamic(run, *, restart=None, **params):
    """Advance to the absolute duration, optionally from a paired checkpoint."""
    c = DynamicFlag(**params)
    astra = astra_module()
    mesh, solid, displaced, beam, cyl, cyl_area = _model(c)
    tip = mesh.indices[-1, :, c.elements[1] // 2]
    probes = _probe_indices(c)
    flow, state, history = _start(restart, c, solid, astra.Flow)
    with flow:
        dyn = LayerNewmark(solid, c.dt, modes=history.basis, enrich=c.enrich)
        channel = _Channel(flow, beam, cyl, cyl_area)
        system = Coupled(
            dyn,
            state,
            [Region("channel", channel, channel)],
            controls=Controls(**c.controls),
            step=flow.step,
        )
        run.metadata.update(
            astra_sha256=_astra_sources(astra),
            astra=flow.config,
            mode="transient Turek–Hron FSI2",
            cells=len(mesh.cells),
            markers=len(cyl) + beam.count,
            reynolds=100,
            lattice_dt_s=c.dt,
            material=solid.materials[0].as_dict(),
            span_m=c.dx,
            dry_frequencies_Hz=history.basis[0] * np.sqrt(0.9 if c.displaced_mass else 1),
            ritz_frequencies_Hz=dyn.frequencies,
            initial_step=flow.step,
            target_step=c.steps,
            restart=restart,
        )
        save_json(run.path / "metadata.json", run.metadata)
        first = max(flow.step + 1, c.steps - round(c.snapshot_window_s / c.dt))
        frames = (
            set(np.linspace(first, c.steps, c.snapshots, dtype=int))
            if c.snapshots > 1
            else {c.steps}
        )
        slots = {step: k for k, step in enumerate(sorted(frames))}
        arrays = {}
        interval = max(1, round(c.checkpoint_s / c.dt))
        while system.step < c.steps:
            old = system.state
            if c.correct_pressure:
                channel.interior_pressure = 2 * history.pressure - history.previous
            accepted = system.advance()
            row = _observe(c, old, accepted, flow, channel, dyn, history, tip, displaced, probes)
            run.record(row)
            if system.step in frames:
                frame = _snapshot(flow, system.state, beam, history.force)
                for key, value in frame.items():
                    if key not in arrays:
                        arrays[key] = np.empty(
                            (len(frames), *np.shape(value)), dtype=np.asarray(value).dtype
                        )
                    arrays[key][slots[system.step]] = value
            if c.checkpoint_s and (system.step % interval == 0 or system.step == c.steps):
                _checkpoint(run.path, c, system, flow, history)
    np.savez_compressed(
        run.path / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        cylinder=cyl,
        dx=c.dx,
        tip=tip,
        **arrays,
    )
    signals = dict(zip(SIGNALS, history.samples.T))
    np.savez_compressed(run.path / "trace.npz", **signals)
    summary = comparison(**signals)
    summary.update(
        max_lattice_speed_sampled=max(np.linalg.norm(v, axis=-1).max() for v in arrays["velocity"])
        * c.lattice_speed,
        max_density_departure_sampled=max(np.abs(r / 1000.0 - 1).max() for r in arrays["density"]),
        final_work_J=history.work,
        final_energy_error_J=row["energy_error_J"],
    )
    return summary
