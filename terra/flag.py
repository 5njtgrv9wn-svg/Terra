"""Steady Turek–Hron CFD1/FSI1 comparison using the optional ASTRA channel.

See docs/flag.md for the physical dimensions, comparisons and decision
rules. Iteration histories cannot be used as a time-dependent simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .materials import Material
from .mesh import block
from .output import save_json
from .solid import Solid
from .wing import _astra_sources, astra_module


@dataclass(frozen=True)
class Flag:
    cells_per_diameter: int = 20
    elements: tuple = (112, 6)
    body: str = "finite"
    lattice_speed: float = 0.02
    blocks: int = 80
    block_s: float = 1.0
    ramp_s: float = 15.0
    spinup_s: float = 25.0
    relaxation: float = 0.5
    threads: int = 4
    ib_iterations: int = 6
    correct_pressure: bool = True

    def __post_init__(self):
        if self.body not in ("rigid", "linear", "finite"):
            raise ValueError("choose rigid, linear or finite flag mechanics")
        if len(self.elements) != 2 or any(
            type(v) is not int or v < 1
            for v in (
                *self.elements,
                self.blocks,
                self.cells_per_diameter,
                self.threads,
                self.ib_iterations,
            )
        ):
            raise ValueError("check integer flag resolution and step controls")
        if self.cells_per_diameter % 10 or self.elements[1] % 2:
            raise ValueError("use a multiple of ten cells per diameter and even thickness mesh")
        if not (
            0 < self.lattice_speed <= 0.06
            and 0 < self.relaxation <= 1
            and 0 <= self.ramp_s <= self.spinup_s < np.inf
            and 0 < self.block_s < np.inf
        ):
            raise ValueError("invalid channel flow scale, relaxation or timing")
        if type(self.correct_pressure) is not bool:
            raise ValueError("correct_pressure must be boolean")

    @property
    def dx(self):
        return 0.1 / self.cells_per_diameter

    @property
    def dt(self):
        return self.dx * self.lattice_speed / 0.2

    @property
    def steps(self):
        return max(1, round(self.block_s / self.dt))

    @property
    def options(self):
        n = self.cells_per_diameter
        return dict(
            shape=(25 * n + 1, 1, 41 * n // 10),
            origin=(0.0, 0.0, self.dx / 2),
            velocity=(0.2, 0.0, 0.0),
            dx=self.dx,
            dt=self.dt,
            nu=0.001,
            rho=1000.0,
            boundary="channel",
            cs=0.0,
            ib_iterations=self.ib_iterations,
            threads=self.threads,
            ramp_steps=round(self.ramp_s / self.dt),
        )


def body(c):
    """Extruded unit-depth model in x,z. Leave the attached arc dry."""
    dx = c.dx
    nx, nz = c.elements
    mesh = block((0.35, dx, 0.02), (nx, 1, nz), origin=(0.25, -0.5 * dx, 0.19))
    x, _, z = mesh.points.T
    x0 = 0.2 + np.sqrt(0.05**2 - (z - 0.2) ** 2)
    x[:] = x0 + (x - 0.25) / 0.35 * (0.6 - x0)
    fixed = np.zeros_like(mesh.points, dtype=bool)
    fixed[:, 1] = True
    fixed[mesh.nodes("x-")] = True
    mat = Material.isotropic(1.4e6, 0.4, 1000.0, name="FSI1")
    solid = Solid(mesh.points, mesh.cells, mat, fixed, enhanced=c.body != "finite")
    # Keep the interpolation near one marker per fluid pitch if the
    # structural mesh is coarser. Exactly one row spans the periodic slice.
    faces = np.vstack([mesh.patches[k] for k in ("z+", "z-", "x+")])
    from .interface import Interface

    quadrature = []
    for i, nodes in enumerate(faces):
        v = mesh.points[nodes]
        p, q = np.maximum(1, np.rint(np.linalg.norm(np.diff(v[:3], axis=0), axis=1) / dx)).astype(
            int
        )
        quadrature.extend(
            (i, (a + 0.5) / p, (b + 0.5) / q, 1.0 / (p * q)) for a in range(p) for b in range(q)
        )
    beam = Interface(mesh.points, faces, quadrature=quadrature)
    start = np.arcsin(0.01 / 0.05)
    arc = 2 * (np.pi - start)
    count = round(0.05 * arc / dx)
    theta = start + (np.arange(count) + 0.5) * arc / count
    cyl = np.column_stack([0.2 + 0.05 * np.cos(theta), np.zeros(count), 0.2 + 0.05 * np.sin(theta)])
    area = np.full(count, 0.05 * arc / count * dx)
    return mesh, solid, beam, cyl, area


def _interior(c, mesh, displacement):
    line = mesh.indices[:, :, c.elements[1] // 2]
    centre = (mesh.points[line] + displacement[line]).mean(axis=1)
    i = np.arange(round(0.30 / c.dx), round(0.55 / c.dx) + 1)
    z = np.interp(i * c.dx, centre[:, 0], centre[:, 2])
    return i, np.rint(z / c.dx - 0.5).astype(int)


def _comparison(c, records):
    last = records[-4:]
    targets = (
        dict(drag_N_m=14.2929, lift_N_m=1.11905)
        if c.body == "rigid"
        else dict(drag_N_m=14.294, lift_N_m=0.7637, tip_x_m=22.7e-6, tip_z_m=820.9e-6)
    )
    settled = len(last) == 4 and last[0]["flow_time_s"] - c.block_s >= c.spinup_s - 1e-10
    out = {}
    for k, t in targets.items():
        values = np.asarray([r[k] for r in last])
        mean = values.mean()
        spread = float(np.ptp(values) / max(abs(mean), 1e-30))
        out[k] = dict(
            reference=t,
            mean=mean,
            error=mean - t,
            relative_error=mean / t - 1,
            range=np.ptp(values),
            relative_range=spread,
        )
        if k in ("lift_N_m", "drag_N_m"):
            settled = settled and spread < 0.01
    motion = max(r["equilibrium_defect_m"] for r in last)
    flux = max(abs(r["flux_imbalance"]) for r in last)
    settled = settled and motion < 1.0e-6 and flux < 0.005
    return dict(
        reference="CFD1" if c.body == "rigid" else "FSI1",
        blocks_used=len(last),
        settled=bool(settled),
        metrics=out,
        max_equilibrium_defect_m=motion,
        max_flux_imbalance=flux,
        max_mass_flux_imbalance=max(abs(r["mass_flux_imbalance"]) for r in last),
        max_density_departure=max(r["density_departure"] for r in last),
        max_mean_slip_fraction=max(r["slip_rms_m_s"] / 0.2 for r in last),
        mean_internal_pressure_Pa=np.mean([r["internal_pressure_Pa"] for r in last]),
        max_internal_pressure_range_Pa=max(r["internal_pressure_range_Pa"] for r in last),
    )


def run_flag(run, **params):
    """Block iteration to steady geometry and load. No fictitious wall velocity."""
    c = Flag(**params)
    astra = astra_module()
    mesh, solid, beam, cyl, cyl_area = body(c)
    zero = np.zeros_like(mesh.points)
    tip = mesh.indices[-1, :, c.elements[1] // 2]
    if c.body == "finite":
        from .finite import Finite

        finite = Finite(solid)
    u = zero.copy()
    records = []
    with astra.Flow(**c.options) as flow:
        run.metadata.update(
            astra_sha256=_astra_sources(astra),
            astra=flow.config,
            mode="steady block iteration",
            cells=len(mesh.cells),
            markers=len(cyl) + beam.count,
            reynolds=20,
            steps_per_block=c.steps,
            lattice_dt_s=c.dt,
            material=solid.materials[0].as_dict(),
            span_m=c.dx,
        )
        save_json(run.path / "metadata.json", run.metadata)
        for block_no in range(1, c.blocks + 1):
            wall = beam.wall(u, zero)
            points = np.vstack([wall.position, cyl])
            areas = np.r_[wall.area, cyl_area]
            totals = np.zeros_like(points)
            stop = np.zeros_like(points)
            slip = 0.0
            for _ in range(c.steps):
                totals += flow.trial(points, stop, areas)
                flow.commit()
                slip += flow.diagnostics()["slip_rms"]
            totals /= c.steps
            fields = flow.fields()
            pressure = fields["pressure"][:, 0]
            vel = fields["velocity"][:, 0]
            density = fields["density"][:, 0]
            row = pressure[_interior(c, mesh, u)]
            force = beam.distribute(totals[: beam.count])
            if c.correct_pressure:
                force += beam.pressure(row.mean(), wall=wall)
            new = u
            if flow.time >= c.spinup_s - 1e-12:
                if c.body == "linear":
                    new = solid.static(force)
                elif c.body == "finite":
                    new = finite.static(force, initial=u)
            # Report the current geometry, not a correction not yet seen by
            # the fluid. The final defect quantifies the remaining mismatch.
            d = new - u
            drag, _, lift = totals.sum(axis=0) / c.dx
            tx, _, tz = np.mean(u[tip], axis=0)
            flux = vel[[0, -1], :, 0].mean(axis=1)
            # The velocity profile and pressure are imposed on two different
            # sections of a weakly compressible flow. Integrate rho*u at
            # each section, including any reverse flow, before differencing.
            mass = (density[[0, -1]] * vel[[0, -1], :, 0]).mean(axis=1)
            record = dict(
                block=block_no,
                step=flow.step,
                flow_time_s=flow.time,
                drag_N_m=drag,
                lift_N_m=lift,
                tip_x_m=tx,
                tip_z_m=tz,
                slip_rms_m_s=slip / c.steps,
                internal_pressure_Pa=row.mean(),
                internal_pressure_range_Pa=np.ptp(row),
                flux_imbalance=(flux[1] - flux[0]) / 0.2,
                mass_flux_imbalance=(mass[1] - mass[0]) / (1000.0 * 0.2),
                density_departure=np.max(np.abs(density / 1000.0 - 1.0)),
                equilibrium_defect_m=np.linalg.norm(d, axis=1).max(),
            )
            records.append(record)
            run.record(record)
            run.status("running", latest=record)
            if block_no < c.blocks:
                u = u + c.relaxation * d
    np.savez_compressed(
        run.path / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        u=u,
        force=force,
        pressure=pressure,
        density=density,
        velocity=vel,
        cylinder=cyl,
        surface=wall.position,
        tip=tip,
        dx=c.dx,
    )
    return _comparison(c, records)
