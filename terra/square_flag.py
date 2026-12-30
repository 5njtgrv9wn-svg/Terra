"""Three-dimensional flag in an otherwise unforced steady wind.

The normalized SI scales are L=U=rho=1. The dry areal mass is one and
the bending rigidity 1e-4. One material sheet couples to one 3-D fluid.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import refinement
from .coupling import Controls, Coupled, Region
from .flapping import cycles
from .output import save_json
from .shell import Plate, PlateStep, Sheet
from .wing import _astra_sources, astra_module


@dataclass(frozen=True)
class SquareFlag:
    cells_per_length: int = 16
    plate_cells: int = 20
    lattice_speed: float = 0.032
    box: tuple = (2, 7, 8, 4)
    seed_m_s: float = 0.001
    steps: int = 20000
    ramp_steps: int = 1000
    snapshots: int = 81
    threads: int = 5
    ib_iterations: int = 6
    marker_subdivision: int = 1
    marker_kernel: str = "roma"
    offset_dx: float = 0.0
    fine_box: Optional[tuple] = None
    controls: dict = field(
        default_factory=lambda: dict(
            rtol=1.0e-5, omega=0.7, force_atol=1e-9, velocity_atol=1.0e-8, displacement_atol=1.0e-11
        )
    )

    def __post_init__(self):
        object.__setattr__(self, "fine_box", refinement.bounds(self.fine_box))
        if (
            not all(
                type(v) is int and v > 0
                for v in [
                    self.cells_per_length,
                    self.plate_cells,
                    self.steps,
                    self.ramp_steps,
                    self.snapshots,
                    self.threads,
                    self.ib_iterations,
                    self.marker_subdivision,
                ]
            )
            or self.cells_per_length < 6
            or self.plate_cells < 4
            or self.plate_cells % 2
            or self.snapshots > self.steps
        ):
            raise ValueError(
                "use a positive even plate grid, valid run lengths and >=6 sites per L"
            )
        if (
            len(self.box) != 4
            or not np.isfinite(self.box).all()
            or min(self.box) < 1
            or self.box[2] < 2
            or self.box[3] < 2
        ):
            raise ValueError("box gives upstream and downstream lengths, span and height in L")
        if not (
            0 < self.lattice_speed <= 0.08
            and np.isfinite(self.seed_m_s)
            and abs(self.seed_m_s) <= 0.1
            and abs(self.offset_dx) <= 0.5
        ):
            raise ValueError("invalid flag speed, perturbation or grid offset")
        if self.marker_kernel not in ("linear", "roma"):
            raise ValueError("flag marker kernel must be linear or roma")
        if self.dt * self.plate_cells > 0.115:
            raise ValueError("refine the fluid time step for the implicit plate iteration")
        if self.plate_cells * self.marker_subdivision < self.cells_per_length:
            raise ValueError("use at least one fluid marker per lattice pitch along each axis")
        Controls(**self.controls)

    @property
    def dx(self):
        return 1.0 / self.cells_per_length

    @property
    def dt(self):
        return self.dx * self.lattice_speed

    def plate(self):
        p = Plate(self.plate_cells, 1.0, 0.01, 100.0, 1008.0, 0.4)
        if self.marker_subdivision > 1:
            p.surface = Sheet(p.points, p.faces, subdivision=(self.marker_subdivision,) * 2)
        return p

    @property
    def flow_options(self):
        a, b, y, z = self.box
        nx, ny, nz = [int(np.ceil(u * self.cells_per_length - 1.0e-10)) for u in [a + b + 1, y, z]]
        return dict(
            shape=(nx + 1, ny, nz),
            **({"fine_box": self.fine_box} if self.fine_box is not None else {}),
            dx=self.dx,
            dt=self.dt,
            rho=1.0,
            nu=0.005,
            origin=(-a, -0.5 * (ny - 1) * self.dx, (self.offset_dx - 0.5 * (nz - 1)) * self.dx),
            velocity=(1.0, 0.0, 0.0),
            cs=0.0,
            collision="recursive",
            boundary="radiation",
            ramp_steps=self.ramp_steps,
            threads=self.threads,
            ib_iterations=self.ib_iterations,
            **({"marker_kernel": self.marker_kernel} if self.marker_kernel != "roma" else {}),
        )


def estimate_square_flag(config, pilot=None):
    from .study import _grid_bytes

    c = SquareFlag(**{k: v for k, v in config.items() if k != "kind"})
    nx, ny, nz = shape = c.flow_options["shape"]
    nodes = (c.plate_cells + 1) ** 2
    output = dict(
        kind="square-flag",
        shape=shape,
        sites=nx * ny * nz,
        steps=c.steps,
        dx_m=c.dx,
        dt_s=c.dt,
        duration_s=c.steps * c.dt,
        plate_nodes=nodes,
        markers=(c.plate_cells * c.marker_subdivision) ** 2,
        lattice_storage_bytes=_grid_bytes(c),
        raw_frame_bytes=c.snapshots * (nodes * 8 * 28 + nx * nz * 8 * 2),
        history_estimate_bytes=c.steps * 620,
    )
    refinement.estimate(c, output)
    if pilot is not None:
        path = Path(pilot)
        case = json.loads((path / "case.json").read_text())
        state = json.loads((path / "status.json").read_text())
        if case.pop("kind") != "square-flag" or state["status"] != "complete":
            raise ValueError("expected a completed square-flag pilot")
        other = SquareFlag(**case)
        if c.flow_options["shape"] != other.flow_options["shape"] or any(
            getattr(c, k) != getattr(other, k)
            for k in [
                "plate_cells",
                "fine_box",
                "marker_subdivision",
                "marker_kernel",
                "ib_iterations",
                "threads",
            ]
        ):
            raise ValueError("pilot grid or solver sizing mismatch")
        output.update(
            projected_wall_s=state["elapsed_s"] * c.steps / other.steps,
            timing_note="Linear scaling of pilot steps including setup. Measure again in large flapping motion.",
        )
    return output


def _section(flow, dx):
    nx, ny, nz = flow.shape
    i, k = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    j = ny // 2

    def probe(col):
        loc = np.column_stack([i.ravel(), np.full(i.size, col), k.ravel()])
        f = flow.probes(loc)
        return f["velocity"].reshape(nx, nz, 3), f["pressure"].reshape(nx, nz)

    v, p = probe(j)
    if ny % 2 == 0:
        other, q = probe(j - 1)
        v = (v + other) * 0.5
        p = (p + q) * 0.5
    curl = np.gradient(v[:, :, 0], dx, axis=1) - np.gradient(v[:, :, 2], dx, axis=0)
    return dict(pressure=p, vorticity_y=curl)


def quality(g):
    """Minimum nodal area ratio and largest turn on any material line."""
    return float(np.min(g.scale)), float(np.rad2deg(np.arccos(g.turn_cosine.min())))


def run_square_flag(params, run):
    c = SquareFlag(**params)
    p = c.plate()
    v = np.zeros_like(p.points)
    v[:, 2] = c.seed_m_s * p.points[:, 0] ** 2
    dyn = PlateStep(p, c.dt)
    s = dyn.initial(v=v)
    astra = astra_module()
    with refinement.flow_class(c, astra)(**c.flow_options) as flow:
        system = Coupled(dyn, s, [Region("wind", flow, p.surface)], controls=Controls(**c.controls))
        run.metadata.update(
            astra_sha256=_astra_sources(astra, c),
            astra=flow.config,
            reference_area_m2=1.0,
            reynolds=200.0,
            lattice_dt_s=c.dt,
            plate_mass_kg=p.mass.sum(),
            poisson=p.nu,
            young_Pa=p.E,
            bending_Nm=p.B,
            markers=p.surface.count,
            model="Green strain, Kirchhoff-Love curvature, lumped translational inertia and a single material layer",
            edge="zero translation along leading line, free rotation",
        )
        save_json(run.path / "metadata.json", run.metadata)
        frames = []
        save = set(np.linspace(1, c.steps, c.snapshots, dtype=int)) | {c.steps}
        if len(save) > c.snapshots:
            save.remove(1)
        initial = sum(dyn.energy(s))
        total = 0.0
        peak = initial
        error = 0.0
        tip = c.plate_cells * (c.plate_cells + 1) + c.plate_cells // 2
        side = np.array([tip - c.plate_cells // 2, tip + c.plate_cells // 2])
        progress = np.zeros((c.steps, 5))
        score = dict(
            max_ratio=0.0,
            max_iterations=0,
            max_slip_rms_m_s=0.0,
            peak_strain=0.0,
            peak_abs_tip_m=0.0,
            peak_velocity_m_s=0.0,
            max_structural_iterations=0,
        )

        def write_frames(name):
            np.savez_compressed(
                run.path / name,
                points=p.points,
                faces=p.faces,
                node_mass=p.mass,
                **{k: np.stack([r[k] for r in frames]) for k in frames[0]},
            )

        turns = flexure = 0.0
        for i in range(1, c.steps + 1):
            old = system.state
            try:
                accepted = system.advance()
            except Exception:
                if frames:
                    # Forensic data from committed states only. Never give
                    # a failed calculation the completed archive name.
                    write_frames("incomplete-fields.npz")
                raise
            s = system.state
            flow_load = s.force.sum(axis=0)
            cd, cy, cl = 2 * flow_load
            diag = flow.diagnostics()
            ke, pe = dyn.energy(s)
            work = 0.5 * np.sum((old.force + s.force) * (s.u - old.u))
            total += work
            imbalance = ke + pe - initial - total
            peak = max(peak, ke + pe)
            error = max(error, abs(imbalance))
            ratio = accepted.history[-1]["ratio"]
            strain = np.max(abs(s.geometry.metric))
            velocity = np.sqrt(np.max(np.sum(s.v**2, axis=1)))
            jac, turn = quality(s.geometry)
            correction = p.turn_energy(s.geometry).sum()
            bending = p.parts(s.geometry)[1].sum()
            turns += correction
            flexure += bending
            score["min_nodal_area_ratio"] = min(score.get("min_nodal_area_ratio", np.inf), jac)
            score["max_edge_turn_deg"] = max(score.get("max_edge_turn_deg", 0.0), turn)
            row = dict(
                step=i,
                min_nodal_area_ratio=jac,
                max_edge_turn_deg=turn,
                time_s=system.time,
                iterations=len(accepted.history),
                ratio=ratio,
                structural_iterations=s.iterations,
                structural_velocity_residual_m_s=s.defect,
                tip_z_m=s.u[tip, 2],
                tip_x_m=s.u[tip, 0],
                left_z_m=s.u[side[0], 2],
                right_z_m=s.u[side[1], 2],
                CD=cd,
                CL=cl,
                CY=cy,
                kinetic_J=ke,
                elastic_J=pe,
                bending_J=bending,
                turn_correction_J=correction,
                work_J=work,
                energy_error_J=imbalance,
                peak_green_component=strain,
                peak_velocity_m_s=velocity,
                coupling_power_gap_W=accepted.power_defect["wind"],
                slip_rms_m_s=diag["slip_rms"],
                slip_max_m_s=diag["slip_max"],
                ib_body_J=diag["ib_body_work"],
                ib_fluid_J=diag["ib_fluid_energy_change"],
            )
            refinement.record(c, flow, row, score)
            run.record(row)
            progress[i - 1] = system.time, s.u[tip, 2], cd, cl, work
            for key, val in [
                ("max_ratio", ratio),
                ("max_iterations", len(accepted.history)),
                ("max_slip_rms_m_s", diag["slip_rms"]),
                ("peak_strain", strain),
                ("peak_abs_tip_m", abs(s.u[tip, 2])),
                ("peak_velocity_m_s", velocity),
                ("max_structural_iterations", s.iterations),
            ]:
                score[key] = max(score[key], val)
            if i in save:
                frames.append(
                    dict(
                        step=i,
                        u=s.u,
                        v=s.v,
                        a=s.a,
                        force=s.force,
                        **p.fields(s.geometry),
                        **_section(flow, c.dx),
                    )
                )
        write_frames("fields.npz")
        t, z, drag, lift, work = progress.T
        study = cycles(t, z, after=c.ramp_steps * c.dt, drag=drag, lift=lift, work=work)
        # A quarter turn in one element is a very coarse local fold.
        # Keep the measured signal, but exclude such runs from validation.
        study["fold_screen_passed"] = bool(score["max_edge_turn_deg"] < 90)
        study["passed"] = study["passed"] and study["fold_screen_passed"]
        score.update(
            turn_energy_fraction=turns / flexure if flexure > 0 else None,
            max_energy_error_J=error,
            peak_energy_J=peak,
            relative_energy_error=error / peak if peak else None,
            measurement=study,
        )
        return score
