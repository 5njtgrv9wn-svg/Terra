"""Finite, vertically mounted square-edge wing in water under root translation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .coupling import Controls, Coupled, Region
from .output import save_json
from .plunge_image import IMAGE_HISTORY, RootImage, image_report, root_index
from .plunge_plate import Motion, PlungeDynamics, Ritz, Specimen
from .plunge_response import compare
from .wing import _astra_sources, astra_module


def _nominal_speed():
    """Infer one dimensional realization from the nominal PTFE λ=3.4."""
    p = Specimen()
    return float(np.sqrt(p.EI_Nm2 / (0.5 * 1000 * p.chord_m * p.span_m**3 * 3.4)))


def _controls():
    return dict(
        max_iter=60,
        rtol=1.0e-5,
        omega=0.22,
        force_atol=1.0e-9,
        velocity_atol=1.0e-9,
        displacement_atol=1.0e-12,
    )


@dataclass(frozen=True)
class Plunge:
    condition: str = "pulse"
    rigid: bool = False
    specimen: dict = field(default_factory=dict)
    rho_kg_m3: float = 1000.0
    reference_speed_m_s: float = field(default_factory=_nominal_speed)
    reynolds: float = 10000.0
    Sr_c: float = 0.3
    amplitude_over_chord: float = 0.15
    pulse_over_chord: float = 0.004
    pulse_rise_chords: float = 0.2
    modes: int = 8
    order: tuple = (7, 10)
    damping_ratio: float = 0.0
    wall_cells: tuple = (16, 24)
    cells_per_chord: int = 12
    steps_per_chord: int = 720
    steps: int = 5760
    snapshots: int = 49
    box: tuple = (2, 5, 6, 4)
    offset_dx: float = 0.0
    ib_iterations: int = 6
    cs: float = 0.16
    threads: int = 1
    controls: dict = field(default_factory=_controls)
    root_image: bool = False

    def __post_init__(self):
        for field_name in ("order", "wall_cells", "box"):
            object.__setattr__(self, field_name, tuple(getattr(self, field_name)))
        if self.condition not in ("pulse", "driven") or not all(
            type(x) is bool for x in (self.rigid, self.root_image)
        ):
            raise ValueError("expected pulse or driven, with boolean rigid and root_image")
        if self.rigid and set(self.specimen) - {"angle_deg", "span_m", "chord_m"}:
            raise ValueError("the rigid comparison uses the prescribed steel material")
        if (
            len(self.order) != 2
            or len(self.wall_cells) != 2
            or not all(
                type(v) is int and v > 0
                for v in [
                    self.steps,
                    self.threads,
                    self.snapshots,
                    self.cells_per_chord,
                    self.steps_per_chord,
                    self.ib_iterations,
                    *self.wall_cells,
                    *self.order,
                ]
            )
            or self.snapshots > self.steps
            or min(self.wall_cells) < 2
            or max(self.order) > 16
            or type(self.modes) is not int
            or not 0 <= self.modes <= np.prod(self.order)
            or self.cells_per_chord < 6
            or self.cells_per_chord / self.steps_per_chord > 0.075
            or self.steps_per_chord < 120
        ):
            raise ValueError("invalid resolution, mode count or timing")
        p = self.plate
        if self.wall_cells[0] < self.cells_per_chord or (
            self.wall_cells[1] * p.chord_m < self.cells_per_chord * p.span_m - 1.0e-14
        ):
            raise ValueError("supply at least one marker per lattice pitch in both directions")
        if (
            len(self.box) != 4
            or not np.isfinite(self.box).all()
            or min(self.box) < 1
            or self.box[2] < p.span_m / p.chord_m + 1
            or self.box[3] < 2
            or not -0.5 <= self.offset_dx <= 0.5
            or not 0 <= self.damping_ratio < 1
            or not 0 <= self.cs <= 0.5
            or not all(
                0 < v < np.inf
                for v in [
                    self.rho_kg_m3,
                    self.reference_speed_m_s,
                    self.reynolds,
                    self.Sr_c,
                    self.amplitude_over_chord,
                    self.pulse_over_chord,
                    self.pulse_rise_chords,
                ]
            )
            or self.steps_per_chord / self.Sr_c < 48
            or self.pulse_rise_chords * self.steps_per_chord < 8
        ):
            raise ValueError("invalid flow, material, excitation or boundary controls")
        if self.root_image:
            root_index(self)
        Controls(**self.controls)

    @property
    def plate(self):
        if self.rigid:
            return Specimen(
                **self.specimen,
                thickness_m=0.0015,
                density_kg_m3=7850,
                young_Pa=210.0e9,
                poisson=0.30,
            )
        return Specimen(**self.specimen)

    @property
    def dx(self):
        return self.plate.chord_m / self.cells_per_chord

    @property
    def transit_s(self):
        return self.plate.chord_m / self.reference_speed_m_s

    @property
    def dt(self):
        return self.transit_s / self.steps_per_chord

    @property
    def lift_unit_N(self):
        p = self.plate
        return 0.5 * self.rho_kg_m3 * self.reference_speed_m_s**2 * p.chord_m * p.span_m

    @property
    def markers(self):
        return self.wall_cells[0] * self.wall_cells[1] * (2 if self.root_image else 1)

    @property
    def motion(self):
        if self.condition == "pulse":
            return Motion(
                self.pulse_over_chord * self.plate.chord_m, self.pulse_rise_chords * self.transit_s
            )
        f = self.Sr_c / self.transit_s
        return Motion(self.amplitude_over_chord * self.plate.chord_m, 1 / f, f)

    @property
    def ramp_steps(self):
        return 0 if self.condition == "pulse" else 2 * self.steps_per_chord

    def dynamics(self):
        return PlungeDynamics(
            Ritz(self.plate, self.order, self.rho_kg_m3),
            self.dt,
            self.motion,
            cells=self.wall_cells,
            modes=self.modes,
            rigid=self.rigid,
            damping=self.damping_ratio,
        )

    @property
    def flow_options(self):
        c = self.plate.chord_m
        a, b, sy, sz = self.box
        nx, ny, nz = [int(np.ceil(z * self.cells_per_chord - 1.0e-10)) for z in (a + 1 + b, sy, sz)]
        h = self.dx
        return dict(
            shape=(nx + 1, ny, nz),
            dx=h,
            dt=self.dt,
            rho=self.rho_kg_m3,
            nu=c * self.reference_speed_m_s / self.reynolds,
            origin=(
                -a * c,
                0.5 * (self.plate.span_m - (ny - 1) * h),
                (self.offset_dx - 0.5 * (nz - 1)) * h,
            ),
            velocity=(self.reference_speed_m_s if self.condition == "driven" else 0.0, 0.0, 0.0),
            cs=self.cs,
            collision="recursive",
            boundary="radiation",
            ramp_steps=self.ramp_steps,
            threads=self.threads,
            ib_iterations=self.ib_iterations,
        )


def estimate_plunge(config, pilot=None):
    """Storage and duration from the actual lattice. Require like-for-like pilots."""
    from .study import _grid_bytes

    params = dict(config)
    if params.pop("kind", "plunge") != "plunge":
        raise ValueError("expected a plunge input")
    c = Plunge(**params)
    nx, ny, nz = c.flow_options["shape"]
    n, m = c.wall_cells
    modes = (
        0
        if c.rigid
        else c.modes
        or int(np.prod(c.order)) + (c.order[0] if c.plate.root_spring_Nm_rad is not None else 0)
    )
    result = dict(
        kind="plunge",
        condition=c.condition,
        rigid=c.rigid,
        shape=(nx, ny, nz),
        sites=nx * ny * nz,
        markers=c.markers,
        nodes=(n + 1) * (m + 1),
        modes=modes,
        steps=c.steps,
        dx_m=c.dx,
        dt_s=c.dt,
        duration_s=c.dt * c.steps,
        lattice_storage_bytes=_grid_bytes(c),
        raw_frame_bytes=c.snapshots
        * 8
        * (9 * (n + 1) * (m + 1) + n * m + (11 if c.root_image else 6) * nx * nz),
        history_estimate_bytes=c.steps * (1088 if c.root_image else 960),
    )
    if pilot is not None:
        path = Path(pilot)
        case = json.loads((path / "case.json").read_text())
        status = json.loads((path / "status.json").read_text())
        if case.pop("kind") != "plunge" or status["status"] != "complete":
            raise ValueError("expected completed plunge pilot")
        earlier = Plunge(**case)
        keys = (
            "condition",
            "rigid",
            "root_image",
            "wall_cells",
            "order",
            "modes",
            "controls",
            "specimen",
            "damping_ratio",
            "Sr_c",
            "pulse_over_chord",
            "pulse_rise_chords",
            "amplitude_over_chord",
            "threads",
        )
        if (
            status["samples"] != earlier.steps
            or c.flow_options != earlier.flow_options
            or any(getattr(c, k) != getattr(earlier, k) for k in keys)
        ):
            raise ValueError("pilot mismatch, match flow, drive, material and solver")
        result.update(
            projected_wall_s=status["elapsed_s"] * c.steps / earlier.steps,
            timing_note="Includes startup, extrapolates iterations and throughput from the pilot.",
        )
    return result


def _sample(flow):
    """Average the planes enclosing midspan before taking the y-vorticity."""
    nx, ny, nz = flow.shape
    i, k = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    data = []
    for j in sorted({(ny - 1) // 2, ny // 2}):
        idx = np.column_stack((i.ravel(), np.full(i.size, j), k.ravel()))
        data.append(flow.probes(idx))
    vel, p, sgs = [
        np.mean([d[key] for d in data], axis=0).reshape((nx, nz, *shape))
        for key, shape in (("velocity", [3]), ("pressure", []), ("nu_sgs", []))
    ]
    curl = np.gradient(vel[:, :, 0], flow.dx, axis=1) - np.gradient(vel[:, :, 2], flow.dx, axis=0)
    return dict(velocity=vel, pressure=p, nu_sgs=sgs, vorticity_y=curl)


def _track(c, run, dyn, flow):
    controls = Controls(**c.controls)
    if c.root_image:
        flow = RootImage(flow, c)
    system = Coupled(dyn, dyn.initial(), [Region("water", flow, dyn.surface)], controls=controls)
    p = c.plate
    save = set(np.linspace(1, c.steps, c.snapshots, dtype=int)) if c.snapshots > 1 else {c.steps}
    frames = []
    hist = {
        k: np.empty(c.steps)
        for k in (
            "time_s",
            "root_z_m",
            "tip_z_m",
            "near_z_m",
            "lift_N",
            "CL",
            "CD",
            "relative_tip_m",
            "root_force_N",
        )
    }
    if c.root_image:
        hist.update({k: np.empty(c.steps) for k in IMAGE_HISTORY})
    # Report both the endpoint and a station inside the tip. The experimental
    # digital image correlation did not reach either exact end of the span.
    mids = (
        dyn.plate.shapes([p.chord_m / 2] * 2, [p.span_m, 0.95 * p.span_m], dyn.count) * p.normal[2]
    )
    chord_slope = (dyn.phi[-1] - dyn.phi[dyn.cells[1]]) / p.chord_m
    scores = dict(trials=0, steps=c.steps, markers=c.markers)
    initial = sum(dyn.energy(system.state))
    total = dict(work_J=0.0, root_work_J=0.0, loss_J=0.0, base_quadrature_J=0.0)
    peak = 0.0
    slip_sum = 0.0

    def write(name):
        np.savez_compressed(
            run.path / name,
            points=dyn.points,
            faces=dyn.faces,
            **{k: np.stack([r[k] for r in frames]) for k in frames[0]},
        )

    def record_peak(name, value):
        scores[name] = max(scores.get(name, 0.0), float(value))

    for step in range(1, c.steps + 1):
        old = system.state
        try:
            result = system.advance()
        except Exception:
            if frames:
                write("incomplete-fields.npz")
            raise
        s = result.state
        diag = flow.diagnostics()
        drag, side, lift = s.force.sum(axis=0)
        ke, pe = dyn.energy(s)
        ledger = dyn.balance(old, s)
        for key, value in ledger.items():
            total[key] += value
        imbalance = ke + pe - initial - total["work_J"] - total["root_work_J"] + total["loss_J"]
        residual = imbalance - total["base_quadrature_J"]
        peak = max(peak, ke + pe)
        disp, near = mids @ s.q
        slope = np.hypot(dyn.slope_x @ s.q, dyn.slope_y @ s.q).max()
        end = result.history[-1]
        check = end["regions"]["water"]
        row = dict(
            step=step,
            time_s=system.time,
            time_chords=step / c.steps_per_chord,
            root_z_m=s.base.z,
            root_velocity_m_s=s.base.v,
            root_acceleration_m_s2=s.base.a,
            tip_z_m=s.base.z + disp,
            near_z_m=s.base.z + near,
            relative_tip_m=disp,
            max_slope=slope,
            tip_twist_deg=np.degrees(np.arctan(chord_slope @ s.q)),
            lift_N=lift,
            drag_N=drag,
            side_N=side,
            CL=lift / c.lift_unit_N,
            CD=drag / c.lift_unit_N,
            root_force_N=s.root_N,
            kinetic_J=ke,
            elastic_J=pe,
            **ledger,
            energy_error_J=imbalance,
            corrected_energy_error_J=residual,
            ratio=end["ratio"],
            iterations=len(result.history),
            omega=end["omega"],
            residual_m=check["u_m"],
            residual_m_s=check["v_m_s"],
            residual_N=check["f_N"],
            coupling_power_gap_W=result.power_defect["water"],
            slip_rms_m_s=diag["slip_rms"],
            slip_max_m_s=diag["slip_max"],
            ib_body_J=diag["ib_body_work"],
            ib_fluid_J=diag["ib_fluid_energy_change"],
        )
        if c.root_image:
            row.update({k: diag[k] for k in IMAGE_HISTORY})
        run.record(row)
        for key in hist:
            hist[key][step - 1] = row[key]
        scores["trials"] += row["iterations"]
        slip_sum += diag["slip_rms"] ** 2
        for key in (
            "iterations",
            "ratio",
            "slip_rms_m_s",
            "slip_max_m_s",
            "coupling_power_gap_W",
            "relative_tip_m",
            "tip_z_m",
            "tip_twist_deg",
            "energy_error_J",
            "corrected_energy_error_J",
        ):
            record_peak("peak_abs_" + key, abs(row[key]))
        record_peak("max_slope", slope)
        if step in save:
            fields = _sample(flow)
            if c.root_image:
                fields.update(flow.image_fields())
            record_peak(
                "slice_peak_Mach",
                np.linalg.norm(fields["velocity"], axis=2).max() * np.sqrt(3) * c.dt / c.dx,
            )
            record_peak(
                "slice_peak_relative_density",
                np.max(abs(fields["pressure"])) * 3 * (c.dt / c.dx) ** 2 / c.rho_kg_m3,
            )
            record_peak("slice_peak_sgs_ratio", np.max(fields["nu_sgs"]) / c.flow_options["nu"])
            frames.append(
                dict(
                    step=step,
                    u=s.u,
                    v=s.v,
                    force=s.force,
                    elastic_J=dyn.elastic_by_cell(s),
                    **fields,
                )
            )
    write("fields.npz")
    if c.root_image:
        scores["root_image"] = image_report(c, hist, frames)
    scores.update(
        rms_slip_m_s=np.sqrt(slip_sum / c.steps),
        mean_trials=scores["trials"] / c.steps,
        peak_energy_J=peak,
        relative_energy_error=scores["peak_abs_energy_error_J"] / peak if peak > 0 else None,
        cumulative=total,
        comparison=compare(c, hist, dyn.plate.Hz[0]),
    )
    return scores


def run_plunge(params, run):
    """Run a new case. No trial crosses the common time without full convergence."""
    c = Plunge(**params)
    p = c.plate
    dyn = c.dynamics()
    astra = astra_module()
    with astra.Flow(**c.flow_options) as flow:
        run.metadata.update(
            astra_sha256=_astra_sources(astra),
            astra=flow.config,
            specimen=asdict(p),
            reference_speed_m_s=c.reference_speed_m_s,
            reference_area_m2=p.span_m * p.chord_m,
            reference_force_N=c.lift_unit_N,
            reference_Re=c.reynolds,
            stiffness_parameter=p.EI_Nm2 / (c.lift_unit_N * p.free_m**2),
            dt_s=c.dt,
            transit_s=c.transit_s,
            prescribed=asdict(c.motion),
            modes=dyn.count,
            dry_Hz=dyn.plate.Hz[: dyn.count],
            mass_kg=p.mass_kg,
            markers=c.markers,
            root="prescribed translation in lab z",
            near_tip_span_fraction=0.95,
            energy="kinetic includes absolute base motion, elastic includes submerged tension and support",
            model="mass-normalized linear Kirchhoff-Love plate, one immersed midsurface",
            fluid="3-D continuous water, periodic images in y,z, no holder or tank surfaces",
        )
        if c.root_image:
            run.metadata.update(
                root_image=dict(
                    plane_y_m=0.0,
                    twice_root_index=root_index(c),
                    half_markers=dyn.surface.count,
                    interpretation="reflected wing in periodic water, monitor departure from symmetry",
                    force="half the virtual work of the mirrored pair",
                ),
            )
        save_json(run.path / "metadata.json", run.metadata)
        return _track(c, run, dyn, flow)
