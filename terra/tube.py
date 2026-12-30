"""One elastic sleeve, surrounding annular flow and independent bore flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from .acoustics import Duct
from .coupling import Controls, Coupled, Region
from .materials import get_material
from .mesh import tube
from .output import write_vtu
from .solid import Newmark, Solid


@dataclass(frozen=True)
class TubeCase:
    inner_m: float
    outer_m: float
    jacket_m: float
    length_m: float
    shape: tuple
    material: Union[str, dict]
    dt_s: float
    steps: int
    bore: dict
    annulus: dict
    controls: dict
    damping_s: float = 0.0
    snapshots: int = 30

    def __post_init__(self):
        if (
            len(self.shape) != 3
            or any(type(n) is not int or n < 1 for n in (*self.shape, self.steps, self.snapshots))
            or not 0 < self.inner_m < self.outer_m < self.jacket_m < np.inf
            or self.shape[1] % 4
            or not 0 < self.length_m < np.inf
            or not 0 < self.dt_s < np.inf
        ):
            raise ValueError("invalid tube geometry, time horizon or snapshot count")


def tube_supports(mesh):
    """Axial stops at the ends and tangential symmetry constraints at quadrants."""
    fixed = np.zeros_like(mesh.points, dtype=bool)
    fixed[mesh.nodes("inlet", "outlet"), 2] = True
    n = mesh.shape[1]
    if n % 4:
        raise ValueError("choose a multiple of four azimuthal cells")
    fixed[mesh.indices[:, [0, n // 2], :], 1] = True
    fixed[mesh.indices[:, [n // 4, 3 * n // 4], :], 0] = True
    return fixed


def _boundary(spec):
    # A steady gauge pressure, sealed end, or a compact, smooth pulse.
    if spec is None:
        return None
    if type(spec) in (float, int):
        return float(spec)
    if not isinstance(spec, dict) or set(spec) != {"peak_Pa", "start_s", "duration_s"}:
        raise ValueError("use a number, null or a pressure pulse for each end")
    peak, start, length = spec["peak_Pa"], spec["start_s"], spec["duration_s"]
    if not np.isfinite([peak, start, length]).all() or not length > 0:
        raise ValueError("invalid pulse")

    def pressure(t):
        return (
            peak * np.sin(np.pi * (t - start) / length) ** 2 if start < t < start + length else 0.0
        )

    return pressure


def _duct(
    surface, area, c, *, rho_kg_m3, sound_speed_m_s, inlet, outlet, drag_per_s=0.0, initial_Pa=0.0
):
    return Duct(
        surface,
        dt=c.dt_s,
        length=c.length_m,
        area=area,
        cells=c.shape[2],
        rho=rho_kg_m3,
        speed=sound_speed_m_s,
        inlet=_boundary(inlet),
        outlet=_boundary(outlet),
        drag=drag_per_s,
        p0=initial_Pa,
    )


def make_system(c, mesh, solid):
    n = mesh.shape[1]
    # Match the inscribed polygonal areas used in the structural mesh.
    ratio = n * np.sin(2 * np.pi / n) / 2
    bore = _duct(mesh.surface("bore"), ratio * c.inner_m**2, c, **c.bore)
    outside = _duct(mesh.surface("outer"), ratio * (c.jacket_m**2 - c.outer_m**2), c, **c.annulus)
    regions = [Region("inside", bore, bore.surface), Region("outside", outside, outside.surface)]
    dyn = Newmark(solid, c.dt_s, beta=c.damping_s)
    force = sum(r.surface.distribute(r.flow.forces()) for r in regions)
    system = Coupled(dyn, dyn.initial(force=force), regions, controls=Controls(**c.controls))
    return system


def tube_solve(c, mesh, solid, run=None, *, collect_loads=0):
    """Rebuild both fluids at t=0 on the given design. Return sampled loads and metrics."""
    system = make_system(c, mesh, solid)
    dyn = system.dynamics
    fluids = [r.flow for r in system.regions]
    probe = mesh.indices[0, 0, c.shape[2] // 2]
    initial_energy = sum(f.energy() for f in fluids)
    work = loss = 0.0
    max_defect = max_pressure = max_disp = fluid_defect = 0.0
    snapshots, loads = [], []
    sample_steps = set(np.linspace(1, c.steps, min(c.steps, c.snapshots), dtype=int)) | {c.steps}
    load_steps = set(np.linspace(1, c.steps, min(c.steps, collect_loads), dtype=int))
    maxit = 0
    worst = 0.0
    for i in range(1, c.steps + 1):
        s0 = system.state
        a = system.advance()
        state = a.state
        ek, es = dyn.energy(state)
        ef = sum(f.energy() for f in fluids)
        work += sum(f.balance["ends_J"] for f in fluids)
        v = 0.5 * (s0.v + state.v).ravel()
        loss += sum(f.balance["drag_J"] for f in fluids) + c.dt_s * c.damping_s * v @ (solid.K @ v)
        defect = ek + es + ef + loss - work - initial_energy
        max_defect = max(max_defect, abs(defect))
        fluid_defect = max(fluid_defect, *(abs(f.balance["defect_J"]) for f in fluids))
        max_disp = max(max_disp, float(np.max(np.linalg.norm(state.u, axis=1))))
        max_pressure = max(max_pressure, float(np.abs(fluids[1].pressure).max()))
        maxit = max(maxit, len(a.history))
        last = a.history[-1]
        worst = max(worst, last["ratio"])
        if i in load_steps:
            loads.append(a.force)
        if run is not None:
            row = dict(
                step=i,
                time_s=a.time,
                iterations=len(a.history),
                ratio=last["ratio"],
                bore_radial_m=state.u[probe, 0],
                kinetic_J=ek,
                elastic_J=es,
                fluid_J=ef,
                end_work_J=work,
                dissipation_J=loss,
                energy_defect_J=defect,
            )
            for r in system.regions:
                d = r.flow
                j = d.cells // 2
                row.update(
                    {
                        r.name + "_p_Pa": d.pressure[j],
                        r.name + "_speed_m_s": d.velocity[j],
                        r.name + "_work_J": d.balance["wall_J"],
                        r.name + "_motion_residual_m": last["regions"][r.name]["u_m"],
                        r.name + "_force_residual_N": last["regions"][r.name]["f_N"],
                    }
                )
            run.record(row)
            if i in sample_steps:
                fields = solid.fields(state.u)
                snapshots.append(
                    (
                        i,
                        state.u,
                        fields.peak_von_mises,
                        fields.energy_density,
                        np.stack([f.pressure for f in fluids]),
                        np.stack([f.velocity for f in fluids]),
                    )
                )
    if run is not None:
        names = ("step", "u", "peak_von_mises", "energy_density", "pressure", "velocity")
        np.savez_compressed(
            run.path / "fields.npz",
            points=mesh.points,
            cells=mesh.cells,
            volume=solid.volumes,
            material_ids=[m.id for m in solid.materials],
            **{k: np.asarray(v) for k, v in zip(names, zip(*snapshots))},
        )
        write_vtu(run.path / "last.vtu", solid, a.state.u, velocity=a.state.v, force=a.force)
    return np.asarray(loads), dict(
        max_displacement_m=max_disp,
        max_outside_pressure_Pa=max_pressure,
        max_energy_defect_J=max_defect,
        pulse_work_J=work,
        initial_energy_J=initial_energy,
        loss_J=loss,
        max_duct_defect_J=fluid_defect,
        max_iterations=maxit,
        worst_accepted_ratio=worst,
    )


def run_tube(config, run):
    c = TubeCase(**config)
    mesh = tube(c.inner_m, c.outer_m, c.length_m, c.shape)
    m = get_material(c.material)
    solid = Solid(mesh.points, mesh.cells, m, tube_supports(mesh))
    run.metadata.update(
        material=m.as_dict(),
        mass_kg=solid.mass,
        shape=c.shape,
        energy="acoustic + solid + drag + Rayleigh loss - end work - initial",
    )
    _, metrics = tube_solve(c, mesh, solid, run)
    return metrics
