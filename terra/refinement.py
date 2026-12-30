"""Optional ASTRA fine-box diagnostics at synchronized fine and coarse times."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np


def module():
    try:
        return importlib.import_module("refined_les")
    except ModuleNotFoundError as e:
        if e.name != "refined_les":
            raise
        raise RuntimeError("fine_box requires the refinement-enabled ASTRA LES extension") from e


def bounds(box):
    if box is None:
        return None
    if not (
        isinstance(box, (list, tuple))
        and len(box) == 2
        and all(isinstance(p, (list, tuple)) and len(p) == 3 for p in box)
        and all(type(i) is int for p in box for i in p)
    ):
        raise ValueError("fine_box requires two integer triplets")
    return tuple(map(tuple, box))


def flow_class(c, astra):
    if c.fine_box is None:
        return astra.Flow
    ref = module()
    if Path(ref.__file__).resolve().parent != Path(astra.__file__).resolve().parent:
        raise RuntimeError("load refined_les and astra_les from the same build")
    return ref.RefinedFlow


def estimate(c, output):
    if c.fine_box is None:
        return
    shape = c.flow_options["shape"]
    grid = module().RefinedFlow.grid_bytes(shape, c.flow_options["boundary"], fine_box=c.fine_box)
    counts = np.array(shape, dtype=np.int64)
    local = np.subtract(*reversed(c.fine_box)) + 1
    outer = counts // 2 + (counts == 1)
    if c.flow_options["boundary"] != "periodic":
        outer[0] += 1
    nf, nc = int(np.prod(local)), int(np.prod(outer))
    chk = (nf + nc) * 160 if getattr(c, "checkpoint_every", 0) else 0
    # Field copies for the display slice and optional composite writeout.
    field = int(np.prod(counts if getattr(c, "save_volume", False) else counts[::2]))
    if "lattice_storage_bytes" in output:
        output["lattice_storage_bytes"] = grid
    output.update(
        fine_box=c.fine_box,
        local_shape=local.tolist(),
        outer_shape=outer.tolist(),
        native_grid_bytes=grid,
        lattice_updates=nf * c.steps + nc * ((c.steps + 1) // 2),
        field_copy_bytes=48 * field,
        checkpoint_populations_bytes=chk,
        peak_checkpoint_disk_bytes=2 * chk,
        note="Equivalent uniform shape. Actual allocations include the fine subdomain and the "
        "coarse exterior. Update counts exclude retries, transfers and halo staging. "
        "Budget extra for the structure, work arrays, link history and flux registers.",
    )


def slice_fields(flow, c):
    """Read only the image plane. Include both grids in the stability diagnostics."""
    nx, ny, nz = flow.shape
    i, k = np.indices((nx, nz))
    xyz = np.column_stack([i.ravel(), np.full(nx * nz, ny // 2), k.ravel()])
    v = flow.probes(xyz)
    values = flow.extrema()
    diag = dict(
        max_lattice_mach=float(values["speed_max"] * np.sqrt(3) * c.dt / c.dx),
        peak_density_departure=float(values["density_departure_max"] / c.rho_kg_m3),
        max_sgs_ratio=float(values["nu_sgs_max"] / c.nu_m2_s),
    )
    u = v["velocity"].reshape(nx, nz, 3)
    p = v["pressure"].reshape(nx, nz)
    sgs = v["nu_sgs"].reshape(nx, nz)
    return u, p, sgs, diag


_CHANNELS = {
    "pressure_rms": "grid_pressure_rms_Pa",
    "pressure_max": "grid_pressure_max_Pa",
    "velocity_rms": "grid_velocity_rms_m_s",
    "velocity_max": "grid_velocity_max_m_s",
    "flux_mass_kg": "grid_flux_mass_kg",
    "flux_x_Ns": "grid_flux_x_Ns",
    "flux_y_Ns": "grid_flux_y_Ns",
    "flux_z_Ns": "grid_flux_z_Ns",
}


def record(c, flow, row, score):
    if c.fine_box is None:
        return
    # On an odd step the last synchronized state belongs to the previous
    # interval. Never charge its flux twice. Ignore masked rows in statistics.
    shared = flow.step % 2 == 0
    row["grid_sync"] = int(shared)
    state = flow.interface_diagnostics() if shared else None
    if shared and (state is None or state["step"] != row["step"] or state["sites"] <= 0):
        raise ValueError("missing synchronized grid diagnostics")
    for k, label in _CHANNELS.items():
        value = float(state[k]) if shared else 0.0
        if not np.isfinite(value):
            raise ValueError("invalid grid diagnostics")
        row[label] = value
        if shared:
            key = "max_abs_" + label
            score[key] = max(score.get(key, 0.0), abs(value))
            if k.startswith("flux"):
                key = "sum_" + label
                score[key] = score.get(key, 0.0) + value
    score["grid_synchronizations"] = score.get("grid_synchronizations", 0) + int(shared)
