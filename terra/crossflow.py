"""A repeated, clamped pipe span exposed to crossflow with an acoustically active bore.

The gas uses ASTRA. Choose a one-dimensional bore with transverse column
inertia or a three-dimensional liquid with consistent acoustic inertia.
Neither inner fluid model includes axial mean-flow transport.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Union

import numpy as np
from scipy import sparse

from .coupling import Controls, Coupled, Region
from .materials import get_material
from .mesh import tube
from .output import save_json, write_hex_vtu, write_vtu
from .solid import Newmark, Solid
from .tube import _duct
from .wing import _astra_sources, astra_module


@dataclass(frozen=True)
class Crossflow:
    inner_m: float
    outer_m: float
    length_m: float
    shape: tuple
    material: Union[str, dict]
    bore: dict
    speed_m_s: float
    rho_kg_m3: float
    nu_m2_s: float
    cells_per_diameter: int
    lattice_speed: float
    clearance: tuple  # upstream, downstream and transverse half-width, in D
    steps: int
    ramp_steps: int
    controls: dict
    damping_s: float = 0.0
    cs: float = 0.16
    ib_iterations: int = 5
    threads: int = 1
    snapshots: int = 21
    modes: int = 0
    boundary: str = "open"
    collision: str = "regularized"

    def __post_init__(self):
        if self.boundary not in ("open", "radiation"):
            raise ValueError("choose the open or radiation crossflow boundary")
        if self.collision not in ("regularized", "recursive"):
            raise ValueError("choose the regularized or recursive collision")
        if (
            len(self.shape) != 3
            or len(self.clearance) != 3
            or any(
                type(i) is not int or i <= 0
                for i in (
                    *self.shape,
                    self.cells_per_diameter,
                    self.steps,
                    self.threads,
                    self.ib_iterations,
                    self.snapshots,
                )
            )
            or any(type(i) is not int or i < 0 for i in (self.ramp_steps, self.modes))
            or self.shape[2] < 2
            or self.shape[1] < 8
            or self.cells_per_diameter < 6
        ):
            raise ValueError("invalid tube or crossflow grid, horizon or step count")
        if (
            not 0 < self.inner_m < self.outer_m < np.inf
            or not 0 < self.lattice_speed <= 0.1
            or not 0 <= self.damping_s < np.inf
            or not 0 <= self.cs <= 1
            or not all(
                0 < x < np.inf
                for x in (self.length_m, self.speed_m_s, self.rho_kg_m3, self.nu_m2_s)
            )
            or not all(1.5 <= x < np.inf for x in self.clearance)
        ):
            raise ValueError("check pipe, crossflow and boundary clearances")
        nz = self.length_m / self.dx
        if nz < 4 or abs(nz - round(nz)) > 1.0e-8:
            raise ValueError("periodic span must contain an integer number of lattice spacings")
        if not isinstance(self.bore, dict) or self.bore.get("model", "duct") not in (
            "duct",
            "acoustic-3d",
        ):
            raise ValueError("choose a duct or acoustic-3d bore")
        if self.volumetric:
            from .bore import dimensions

            dimensions(*self.shape[1:], self.bore.get("radial_layers"))
            if "drag_per_s" in self.bore:
                raise ValueError("drag_per_s belongs to the axial duct")
        elif "radial_layers" in self.bore:
            raise ValueError("radial_layers belongs to the 3-D bore")
        Controls(**self.controls)

    @property
    def volumetric(self):
        return self.bore.get("model") == "acoustic-3d"

    @property
    def dx(self):
        return 2 * self.outer_m / self.cells_per_diameter

    @property
    def dt_s(self):
        return self.dx * self.lattice_speed / self.speed_m_s

    @property
    def flow_options(self):
        up, down, side = self.clearance
        nx = int(np.ceil((up + down) * self.cells_per_diameter)) + 1
        ny = int(np.ceil(2 * side * self.cells_per_diameter))
        shape = (nx, ny, int(round(self.length_m / self.dx)))
        origin = (-up * 2 * self.outer_m, -0.5 * (ny - 1) * self.dx, 0.0)
        return dict(
            shape=shape,
            dx=self.dx,
            dt=self.dt_s,
            rho=self.rho_kg_m3,
            nu=self.nu_m2_s,
            velocity=(self.speed_m_s, 0.0, 0.0),
            origin=origin,
            cs=self.cs,
            boundary=self.boundary,
            **({"collision": self.collision} if self.collision != "regularized" else {}),
            threads=self.threads,
            ramp_steps=self.ramp_steps,
            ib_iterations=self.ib_iterations,
        )


def column_inertia(mesh, length, kg_per_m):
    """Consistent line mass for transverse section translations.

    T averages displacements over the inner circumference at each z station.
    Piecewise linear interpolation in z uses the exact 2 by 2 line mass.
    """
    if not 0 < kg_per_m < np.inf:
        raise ValueError("liquid transverse line mass must exceed displaced numerical gas")
    ids = mesh.indices[0, :-1, :].T
    nt, nz = mesh.shape[1:]
    T = sparse.csr_matrix(
        (np.full(ids.size, 1.0 / nt), ids.ravel(), np.arange(nz + 2) * nt),
        shape=(nz + 1, len(mesh.points)),
    )
    main = np.full(nz + 1, 4.0)
    main[0] = main[-1] = 2.0
    M = sparse.diags([np.ones(nz), main, np.ones(nz)], [-1, 0, 1]) * (kg_per_m * length / nz / 6)
    return sparse.kron(T.T @ M @ T, np.diag([1.0, 1.0, 0.0]), format="csr")


def _without_gas(model, mesh, length, gas_line_mass):
    """Subtract numerical gas inertia while keeping the physical mass positive.

    The correction acts only on the section mean on the inner ring. For
    this uniform, extruded pipe, all nonzero azimuthal harmonics are mass
    orthogonal to that mean. The axial line mass factors out. Condensing the
    remaining radial translation block gives the exact positivity threshold.
    """
    ids = np.empty(len(mesh.points), dtype=int)
    for j, ring in enumerate(mesh.indices):
        ids[ring.ravel()] = j
    radial = sparse.csr_matrix(
        (np.ones(len(ids)), (np.arange(len(ids)), ids)), shape=(len(ids), mesh.shape[0] + 1)
    )
    reduced = (radial.T @ model.M[::3, ::3] @ radial).toarray()
    unit = np.zeros(len(reduced))
    unit[0] = 1.0
    if gas_line_mass * length * np.linalg.solve(reduced, unit)[0] >= 1.0:
        raise ValueError("excessive displaced gas mass for this shell")
    return model.M - column_inertia(mesh, length, gas_line_mass)


def prepare(c):
    mesh = tube(c.inner_m, c.outer_m, c.length_m, c.shape)
    fixed = mesh.nodes("inlet", "outlet")
    model = Solid(mesh.points, mesh.cells, get_material(c.material), fixed)
    nt, nz = c.shape[1:]
    coeff = nt * np.sin(2 * np.pi / nt) / 2
    settings = {k: v for k, v in c.bore.items() if k != "model"}
    inertial = copy(model)
    if c.volumetric:
        from .bore import build_cavity

        bore = build_cavity(mesh, c.dt_s, **settings)
        # The pressure field supplies the full liquid inertia. Subtract
        # only the numerical gas translating inside the diffuse outer wall.
        kg_per_m = -coeff * c.outer_m**2 * c.rho_kg_m3
        inertial.M = _without_gas(model, mesh, c.length_m, -kg_per_m)
    else:
        bore = _duct(mesh.surface("bore"), coeff * c.inner_m**2, c, **settings)
        kg_per_m = coeff * (c.inner_m**2 * bore.rho - c.outer_m**2 * c.rho_kg_m3)
        inertial.M = model.M + column_inertia(mesh, c.length_m, kg_per_m)
    # Keep .mass as the actual structural mass. Added transverse inertia is
    # directional, so a scalar sum would misstate mass for axial motion.
    ds = 2 * c.outer_m * np.sin(np.pi / nt)
    sub = (max(1, round(ds / c.dx)), max(1, round(c.length_m / (nz * c.dx))))
    outer = mesh.surface("outer", subdivision=sub)
    return mesh, inertial, bore, outer, kg_per_m


def midpoint_pressure(pressure, grid=None):
    """Linearly interpolate a cell-centered duct or a nodal liquid at z=L/2."""
    count = len(pressure) if grid is None else len(grid.stations)
    j = count // 2
    if grid is None:
        return pressure[j] if count % 2 else 0.5 * (pressure[j - 1] + pressure[j])
    mean = grid.average @ pressure[grid.stations[j]]
    if count % 2:
        return mean
    return 0.5 * (mean + grid.average @ pressure[grid.stations[j - 1]])


def _slice(flow, c):
    fields = flow.fields()
    k = flow.shape[2] // 2
    u = fields["velocity"][:, :, k]
    vort = np.gradient(u[:, :, 1], c.dx, axis=0) - np.gradient(u[:, :, 0], c.dx, axis=1)
    diag = dict(
        max_lattice_mach=np.sqrt(3 * np.max(np.sum(fields["velocity"] ** 2, axis=-1)))
        * c.dt_s
        / c.dx,
        peak_density_departure=float(np.max(abs(fields["density"] / c.rho_kg_m3 - 1.0))),
        max_sgs_ratio=float(fields["nu_sgs"].max() / c.nu_m2_s),
    )
    return (
        vort.astype("f4"),
        fields["pressure"][:, :, k].astype("f4"),
        fields["nu_sgs"][:, :, k].astype("f4"),
    ), diag


def run_crossflow(params, run):
    c = Crossflow(**params)
    mesh, solid, duct, outer, line_mass = prepare(c)
    dyn = Newmark(solid, c.dt_s, beta=c.damping_s, modes=c.modes or None)
    inside = duct.surface
    state = dyn.initial(force=inside.distribute(duct.forces()))
    astra = astra_module()
    with astra.Flow(**c.flow_options) as flow:
        regions = [Region("inside", duct, inside), Region("outside", flow, outer)]
        system = Coupled(dyn, state, regions, controls=Controls(**c.controls))
        run.metadata.update(
            astra_sha256=_astra_sources(astra),
            astra=flow.config,
            material=solid.materials[0].as_dict(),
            structural_mass_kg=solid.mass,
            transverse_added_kg_m=line_mass,
            cells=len(mesh.cells),
            outside_markers=outer.count,
            inside_markers=inside.count,
            reynolds=2 * c.outer_m * c.speed_m_s / c.nu_m2_s,
            frequencies_Hz=dyn.frequencies,
            lattice_dt_s=c.dt_s,
            acoustic_Courant=c.bore["sound_speed_m_s"] * c.dt_s * c.shape[2] / c.length_m,
            slice_z_m=(flow.shape[2] // 2) * c.dx,
        )
        if c.volumetric:
            run.metadata.update(
                bore_model="acoustic-3d",
                fluid_cells=len(duct.cells),
                fluid_nodes=len(duct.points),
                fluid_volume_m3=duct.volume,
                fluid_mass_kg=duct.volume * duct.rho,
                acoustic_Courant_min_edge=duct.speed * c.dt_s / duct.grid.min_edge,
            )
        save_json(run.path / "metadata.json", run.metadata)
        return _advance(c, run, mesh, system, flow, duct, outer)


def _advance(c, run, mesh, system, flow, duct, outer):
    dyn = system.dynamics
    solid = dyn.solid
    frames = []
    target = set(np.linspace(1, c.steps, min(c.steps, c.snapshots), dtype=int)) | {c.steps}
    center = mesh.indices[-1, :-1, c.shape[2] // 2]
    direction = mesh.points[center, :2] / c.outer_m
    normalizer = c.rho_kg_m3 * c.speed_m_s**2 * c.outer_m * c.length_m
    initial = duct.energy() + sum(dyn.energy(system.state))
    losses = end_work = gas_work = 0.0
    previous_f = np.zeros_like(mesh.points)
    score = {
        k: 0.0
        for k in (
            "max_energy_defect_J",
            "max_iterations",
            "max_ratio",
            "max_slip_rms_m_s",
            "peak_bore_pressure_Pa",
            "peak_midpoint_pressure_Pa",
            "peak_radial_m",
            "peak_crossflow_m",
            "peak_stress_Pa",
            "max_lattice_mach",
            "peak_density_departure",
            "max_sgs_ratio",
        )
    }
    if c.volumetric:
        score.update(
            max_bore_mass_defect_m3=0.0,
            max_bore_energy_defect_J=0.0,
            peak_axial_probe_Pa=0.0,
            peak_diametral_x_Pa=0.0,
            peak_diametral_y_Pa=0.0,
            peak_bore_velocity_m_s=0.0,
        )
    for i in range(1, c.steps + 1):
        old = system.state
        result = system.advance()
        state = result.state
        outer_f = outer.distribute(result.marker_forces["outside"])
        gas_work += 0.5 * np.sum((previous_f + outer_f) * (state.u - old.u))
        previous_f = outer_f
        v = 0.5 * (state.v + old.v).ravel()
        losses += duct.balance["drag_J"] + c.dt_s * c.damping_s * v @ (solid.K @ v)
        end_work += duct.balance["ends_J"]
        kinetic, elastic = dyn.energy(state)
        defect = kinetic + elastic + duct.energy() + losses - end_work - gas_work - initial
        radial = np.sum(state.u[center, :2] * direction, axis=1).mean()
        x, y = state.u[center, :2].mean(axis=0)
        drag, lift, _ = outer_f.sum(axis=0)
        diag = flow.diagnostics()
        it = result.history[-1]
        pressure = duct.pressure
        peak = np.max(abs(pressure))
        if c.volumetric:
            mean_p, px, py = duct.grid.sample(pressure)
        else:
            mean_p = pressure[duct.cells // 2]
        midpoint = midpoint_pressure(pressure, duct.grid if c.volumetric else None)
        row = dict(
            step=i,
            time_s=result.time,
            iterations=len(result.history),
            ratio=it["ratio"],
            gas_drag_N=drag,
            gas_lift_N=lift,
            CD=drag / normalizer,
            CL=lift / normalizer,
            center_x_m=x,
            center_y_m=y,
            radial_m=radial,
            inside_p_Pa=mean_p,
            midpoint_p_Pa=midpoint,
            kinetic_J=kinetic,
            elastic_J=elastic,
            bore_energy_J=duct.energy(),
            end_work_J=end_work,
            gas_work_J=gas_work,
            dissipation_J=losses,
            energy_defect_J=defect,
            slip_rms_m_s=diag["slip_rms"],
        )
        if c.volumetric:
            row.update(
                diametral_x_Pa=px,
                diametral_y_Pa=py,
                bore_kinetic_J=duct.balance["kinetic_J"],
                bore_compression_J=duct.balance["compression_J"],
                bore_wall_work_J=duct.balance["wall_J"],
                bore_volume_change_m3=duct.volume_change,
                bore_outflow_m3=duct.balance["end_outflow_m3"],
                bore_mass_defect_m3=duct.balance["mass_defect_m3"],
                bore_energy_defect_J=duct.balance["defect_J"],
            )
        for name, residual in it["regions"].items():
            row.update(
                {
                    name + "_force_residual_N": residual["f_N"],
                    name + "_motion_residual_m": residual["u_m"],
                }
            )
        run.record(row)
        updates = dict(
            max_energy_defect_J=abs(defect),
            max_iterations=len(result.history),
            max_ratio=it["ratio"],
            max_slip_rms_m_s=diag["slip_rms"],
            peak_bore_pressure_Pa=peak,
            peak_midpoint_pressure_Pa=abs(midpoint),
            peak_radial_m=abs(radial),
            peak_crossflow_m=np.hypot(x, y),
        )
        if c.volumetric:
            updates.update(
                max_bore_mass_defect_m3=abs(duct.balance["mass_defect_m3"]),
                max_bore_energy_defect_J=abs(duct.balance["defect_J"]),
                peak_axial_probe_Pa=abs(mean_p),
                peak_diametral_x_Pa=abs(px),
                peak_diametral_y_Pa=abs(py),
            )
        if i in target:
            velocity = duct.velocity
            if c.volumetric:
                updates["peak_bore_velocity_m_s"] = np.linalg.norm(velocity, axis=-1).max()
            field = solid.fields(state.u)
            section, extra = _slice(flow, c)
            updates.update(extra, peak_stress_Pa=field.peak_von_mises.max())
            frames.append(
                (
                    i,
                    state.u,
                    state.v,
                    result.force,
                    field.peak_von_mises,
                    field.energy_density,
                    pressure,
                    velocity,
                    *section,
                )
            )
        for name, value in updates.items():
            score[name] = max(score[name], value)
    labels = (
        "step",
        "u",
        "v",
        "force",
        "peak_von_mises",
        "energy_density",
        "bore_pressure",
        "bore_velocity",
        "vorticity_z",
        "pressure",
        "nu_sgs",
    )
    liquid = {}
    if c.volumetric:
        liquid.update(
            bore_points=duct.points,
            bore_cells=duct.cells,
            bore_volume=duct.volumes,
            bore_stations=duct.grid.stations,
            bore_ring=duct.grid.ring,
            bore_quads=duct.grid.quads,
            bore_weights=duct.grid.average,
        )
        write_hex_vtu(
            run.path / "bore.vtu",
            duct.points,
            duct.cells,
            {"pressure_Pa": duct.pressure, "velocity_potential_m2_s": duct.potential},
            {"fluid_velocity_m_s": duct.velocity, "volume_m3": duct.volumes},
        )
    np.savez_compressed(
        run.path / "fields.npz",
        **liquid,
        points=mesh.points,
        cells=mesh.cells,
        volume=solid.volumes,
        material_ids=[m.id for m in solid.materials],
        **{k: np.asarray(v) for k, v in zip(labels, zip(*frames))},
    )
    write_vtu(run.path / "last.vtu", solid, state.u, velocity=state.v, force=result.force)
    return dict(score, work_from_outside_J=gas_work, net_end_work_J=end_work, loss_J=losses)
