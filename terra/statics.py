"""Command-line entry for independent, force- or pressure-loaded solids."""

from __future__ import annotations

import numpy as np

from . import solid_hex
from .cavity import wet_surface
from .materials import get_material
from .mesh import block, tube, wing
from .output import write_vtu
from .solid import Fields, Solid
from .solid_archive import material_arrays, read_archive


def _analytic_model(geometry, material, supports):
    params = dict(geometry)
    factory = {"block": block, "tube": tube, "wing": wing}[params.pop("type")]
    mesh = factory(**params)
    fixed = np.zeros_like(mesh.points, dtype=bool)
    for patch, directions in supports.items():
        if not directions or not set(directions) <= set("xyz"):
            raise ValueError(f"invalid support directions on {patch}")
        for direction in directions:
            fixed[mesh.nodes(patch), "xyz".index(direction)] = True
    solid = Solid(mesh.points, mesh.cells, get_material(material), fixed)
    return mesh, solid


def _patch_loads(mesh, loads):
    f = np.zeros_like(mesh.points)
    for row in loads:
        # A tapered face has a varying Jacobian. The four Gauss points
        # integrate its bilinear nodal pressure loads and moments exactly.
        side = wet_surface(mesh.points, mesh.patches[row["patch"]])
        if set(row) == {"patch", "force_N"}:
            resultant = np.asarray(row["force_N"], dtype=float)
            if resultant.shape != (3,):
                raise ValueError("specify the x,y,z components of the total force")
            f += side.distribute(side.area[:, None] * resultant / side.area.sum())
        elif set(row) <= {"patch", "pressure_Pa", "shear_Pa"} and len(row) > 1:
            shear = np.broadcast_to(row.get("shear_Pa", [0, 0, 0]), (side.count, 3))
            f += side.pressure(row.get("pressure_Pa", 0), shear=shear)
        else:
            raise ValueError("use pressure/shear or one integrated force per row")
    return f


def _build_analytic(geometry, material, supports, loads):
    mesh, solid = _analytic_model(geometry, material, supports)
    return solid, _patch_loads(mesh, loads)


def finite_fields(state):
    """Current-volume mean Cauchy stress, reference-volume Green strain and energy."""
    i = [0, 1, 2, 0, 1, 0]
    j = [0, 1, 2, 1, 2, 2]
    volume = state.weights.sum(axis=1)
    w = state.weights / volume[:, None]
    dv = state.weights * np.linalg.det(state.F)
    sigma = state.cauchy[..., i, j]
    avg = np.einsum("eq,eqj->ej", dv / dv.sum(axis=1)[:, None], sigma)
    strain = np.einsum("eq,eqj->ej", w, state.E[..., i, j])
    strain[:, 3:] *= 2.0
    second = np.einsum("eq,eqj->ej", w, state.S[..., i, j])
    return Fields(
        stress=avg,
        strain=strain,
        principal=solid_hex.principal(avg),
        von_mises=solid_hex.von_mises(avg),
        peak_von_mises=solid_hex.von_mises(sigma).max(axis=1),
        energy=state.energy,
        energy_density=state.energy / volume,
    ), second


def run_static(
    run,
    *,
    geometry,
    material=None,
    supports=None,
    loads=None,
    modes=0,
    source=None,
    load_case=None,
    formulation="linear",
    load_steps=1,
):
    if formulation not in ("linear", "stvk") or (formulation == "linear" and load_steps != 1):
        raise ValueError("use linear or stvk mechanics. Only stvk supports incremental loading")
    if formulation == "stvk" and modes:
        raise ValueError("request dry modes in a separate linear solid case")
    extra = {}
    if geometry == "npz":
        if source is None or supports is not None or loads is not None:
            raise ValueError("supply the mesh, fixed supports and force in a single --source NPZ")
        solid, cases, extra = read_archive(run, source, material)
        if load_case is None and len(cases) == 1:
            load_case = 0
        if type(load_case) is not int or not 0 <= load_case < len(cases):
            raise ValueError(f"specify a zero-based load_case from 0 to {len(cases) - 1}")
        f = cases[load_case]
        run.metadata["load_case"] = load_case
    else:
        if source is not None:
            raise ValueError("--source requires geometry set to npz")
        if load_case is not None:
            raise ValueError("load_case requires geometry set to npz")
        solid, f = _build_analytic(geometry, material, supports, loads)
    mats = {m.id: m for m in solid.materials}
    run.metadata.update(
        materials=[m.as_dict() for m in mats.values()], mass_kg=solid.mass, formulation=formulation
    )
    if formulation == "linear":
        u = solid.static(f)
        field = solid.fields(u)
        residual = solid.residual(u, f)
        x = solid.points
    else:
        from .finite import Finite

        model = Finite(solid)
        u = model.static(f, steps=load_steps)
        state = model.gauss(u)
        field, second = finite_fields(state)
        extra.update(second_piola_Pa=second, deformation_gradient=state.F)
        residual = model.internal(u) - f
        x = solid.points + u
    support = np.where(solid.fixed, residual, 0.0)
    imax = int(np.argmax(field.energy_density))
    rmax = int(np.argmax(field.peak_von_mises))
    summary = dict(
        elastic_energy_J=field.energy.sum(),
        external_virtual_work_J=np.sum(f * u),
        max_displacement_m=np.linalg.norm(u, axis=1).max(),
        highest_energy_density_cell=imax,
        highest_stress_cell=rmax,
        peak_von_mises_Pa=field.peak_von_mises[rmax],
        applied_N=f.sum(axis=0),
        reaction_N=support.sum(axis=0),
        net_moment_Nm=np.cross(x, f + support).sum(axis=0),
        free_residual_N=np.linalg.norm(residual.ravel()[solid.free]),
    )
    if modes:
        hz, shapes = solid.modes(modes)
        summary["frequencies_Hz"] = hz
        np.savez_compressed(run.path / "modes.npz", frequency=hz, shapes=shapes)
    laws = material_arrays(solid)
    if formulation == "stvk":
        # The compatible finite formulation has the standard Hex8 reference
        # tangent even if the source used enhanced linear strains.
        laws["enhanced"] = False
    np.savez_compressed(
        run.path / "fields.npz",
        points=solid.points,
        cells=solid.cells,
        volume=solid.volumes,
        **laws,
        **extra,
        step=[1],
        u=u[None],
        force=f[None],
        reaction=support,
        fixed=solid.fixed,
        **{k: v[None] for k, v in vars(field).items()},
    )
    write_vtu(
        run.path / "last.vtu",
        solid,
        u,
        force=f,
        computed=field,
        second_piola=extra.get("second_piola_Pa"),
    )
    run.record(
        dict(
            step=1,
            max_displacement_m=summary["max_displacement_m"],
            elastic_energy_J=summary["elastic_energy_J"],
        )
    )
    return summary
