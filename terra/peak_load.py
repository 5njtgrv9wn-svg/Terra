"""Add the simultaneous force at a wing's global stress maximum to static design."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .envelope import CellEnvelope, load_envelope
from .layup import clamped_wing
from .output import sha256


def check_option(c, enabled):
    if type(enabled) is not bool:
        raise ValueError("include_global_peak must be a boolean")
    if enabled and (not c.track_extrema or c.mount is not None):
        raise ValueError("include_global_peak requires a clamped wing with track_extrema")


def _event(folder, report):
    path = folder / "history.csv"
    k = report["stress_step"]
    best = None
    with path.open(newline="") as file:
        rows = csv.DictReader(file)
        i = report["first_step"] - 1
        for i, r in enumerate(rows, report["first_step"]):
            value = float(r["cell_stress_Pa"])
            if int(r["step"]) != i or not np.isfinite(value) or value < 0:
                raise ValueError("invalid accepted stress history")
            if best is None or value > best[0]:
                best = (value, i, int(r["stress_cell_id"]), int(r["stress_gauss"]))
    if i != report["last_step"] or best != (
        report["peak_stress_Pa"],
        k,
        report["stress_cell_id"],
        report["stress_gauss"],
    ):
        raise ValueError("peak event disagrees with the accepted history")


def verified_peak(c, mesh, folder, active, nodes):
    """Check the event against its clock, solid state and any coincident snapshot."""
    from .mesh import compact_mesh

    cells = np.flatnonzero(active)
    part = compact_mesh(mesh, nodes, cells)
    solid = clamped_wing(c, part)
    score = json.loads((folder / "summary.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    e = score.get("envelope", {})
    if not e or e["accepted_steps"] != status["samples"] or e["last_step"] != c.steps:
        raise ValueError("expected a tracked wing over the full source segment")
    _event(folder, e)
    with np.load(folder / "fields.npz", allow_pickle=False) as f:
        a = load_envelope(folder, f, e)
        u, g = a["critical_u"], a["critical_force"]
        t = e["stress_step"]
        if (
            not np.array_equal(f["node_ids"], nodes)
            or not np.array_equal(f["cell_ids"], cells)
            or not np.array_equal(f["cells"], part.cells)
            or any(
                x.dtype.kind != "f" or x.shape != part.points.shape or not np.isfinite(x).all()
                for x in (u, g)
            )
            or not np.array_equal(u, a["critical_u_elastic"])
            or np.any(u[solid.fixed])
        ):
            raise ValueError("invalid clamped peak geometry, displacement or force")
        if t in f["step"]:
            j = np.searchsorted(f["step"], t)
            if not np.array_equal(g, f["force"][j]) or not np.array_equal(u, f["u"][j]):
                raise ValueError("peak load or motion disagrees with coincident snapshot")
    finite = None
    if c.mechanics == "finite":
        from .finite import Finite

        finite = Finite(solid)
    tracker = CellEnvelope(solid, cells)
    tracker.observe(t, u, g, finite=finite)
    verified = tracker.critical
    for field in ("peak_von_mises", "energy_density", "stress_components_Pa"):
        x, y = verified[field], a["critical_" + field]
        if x.shape != y.shape or not np.allclose(x, y, rtol=1e-9, atol=1e-11):
            raise ValueError("displacement does not reproduce peak stresses and energy")
    if verified["cell_id"] != e["stress_cell_id"] or verified["gauss"] != e["stress_gauss"]:
        raise ValueError("mismatched critical integration point")
    out = np.zeros_like(mesh.points, dtype=float)
    out[nodes] = g
    return (
        out,
        u,
        dict(
            step=t,
            cell_id=e["stress_cell_id"],
            gauss=e["stress_gauss"],
            stress_Pa=e["peak_stress_Pa"],
            envelope_sha256=sha256(folder / "envelope.npz"),
            history_sha256=sha256(folder / "history.csv"),
        ),
    )


def augment(c, mesh, source, batch, enabled):
    """Keep original step order. A coincident global peak gets just one vote."""
    check_option(c, enabled)
    loads, active, nodes, steps = batch
    if not enabled:
        return loads, steps, None
    critical, _, event = verified_peak(c, mesh, Path(source), active, nodes)
    t = event["step"]
    event["added"] = t not in steps
    if event["added"]:
        j = np.searchsorted(steps, t)
        loads = np.concatenate([loads[:j], critical[None], loads[j:]])
        steps = np.insert(steps, j, t)
    elif not np.array_equal(loads[np.searchsorted(steps, t)], critical):
        raise ValueError("inconsistent regular and critical loads")
    event["weight"] = 1.0 / len(steps)
    return loads, steps, event
