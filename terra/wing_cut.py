"""Validate a saved selection of cells from a structured wing envelope."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from . import manifold, pockets
from .budget import Budget
from .materials import get_material
from .mesh import compact_mesh
from .solid_hex import _DN
from .topology import face_graph
from .wing_clearance import retained


def validate_cut(c, mesh, node_ids, cell_ids, *, spars=(), ribs=(), boundary="require"):
    """Reconstruct compact indices and check physical cell attachments.

    Pass the *full* logical wing mesh, and original node and cell numbers.
    Never change a saved selection, including one made by boundary repair.
    Historical audit can allow local singularities on one connected body.
    """
    if boundary not in ("require", "repair", "audit"):
        raise ValueError("wing boundary must be require, repair or audit")
    if mesh.shape != tuple(c.shape) or len(mesh.cells) != np.prod(c.shape):
        raise ValueError("expected the full wing envelope")
    compact = compact_mesh(mesh, np.asarray(node_ids), np.asarray(cell_ids))
    required = retained(mesh.shape, spars, ribs)
    if not np.isin(np.flatnonzero(required), compact.cell_ids).all():
        raise ValueError("the load-carrying wing skin and protected spars and ribs must be intact")
    pockets.validate_cut(c, compact.cell_ids)
    if len(compact.cells) < len(mesh.cells):
        validate_topology(compact.cells, audit=boundary == "audit")
    return compact


def validate_topology(cells, *, audit=False):
    """Require one face-connected body even if every surface is locally regular."""
    parts = connected_components(face_graph(cells), directed=False, return_labels=False)
    if parts != 1:
        raise ValueError(f"wing cut must be one face-connected body, found {parts} components")
    report = manifold.inspect(cells)
    if not report["manifold"]:
        message = (
            f"The wing cut is non-manifold (bad edges = {len(report['bad_edges'])}, "
            f"split vertices = {len(report['split_vertices'])}). "
            "Shared nodes can transfer force at an edge or corner."
        )
        if audit is not True:
            raise ValueError(message)
        warnings.warn(f"Historical audit only. {message}", RuntimeWarning, stacklevel=2)


def _volumes(mesh):
    # Use the same reference quadrature as the solid. Do not trust the
    # archive's volume array or substitute a cell count on a graded mesh.
    x = mesh.points[mesh.cells]
    x -= x.mean(axis=1, keepdims=True)
    return np.linalg.det(x.swapaxes(-1, -2)[:, None] @ _DN).sum(axis=1)


def _check_volume(mesh, ids, limit):
    """Measure the cut on the full physical envelope, including chamber voids."""
    if type(limit) not in (int, float) or not 0 < limit <= 1:
        raise ValueError("invalid wing design volume_fraction")
    volumes = _volumes(mesh)
    if volumes[ids].sum() > (limit + 1e-10) * volumes.sum():
        raise ValueError("wing cut exceeds its declared physical volume budget")


def _dry_density(c):
    """Map dry material properties by original layer, independently of a saved cut."""
    if not isinstance(c.material, list):
        return get_material(c.material).density
    if len(c.material) != c.shape[2]:
        raise ValueError("expected one material per layer for dry mass")
    return np.tile(
        [get_material(layer["material"]).density for layer in c.material],
        c.shape[0] * c.shape[1],
    )


def check_mass(c, mesh, folder, data, config):
    """Enforce the original kg cap even if later loads include new gas spaces.

    Geometry-only inputs can declare their own budget against the current
    case. Designs with a recorded source wing retain its reference mass.
    """
    from .wing import WingCase

    options = config.get("design", {})
    path = Path(folder) / "metadata.json"
    meta = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(options, dict) or not isinstance(meta, dict):
        raise ValueError("invalid wing design options or metadata")
    saved = meta.get("mass_budget")
    mass_keys = ("mass_fraction", "mass_limit_kg")
    if saved is None and all(options.get(k) is None for k in mass_keys):
        if options.get("volume_fraction") is not None:
            return {}
        if not any(k in options for k in (*mass_keys, "volume_fraction")):
            return {}  # Bare geometry without a declared constraint.
    raw = meta.get("case")
    reference = c if raw is None else WingCase(**raw)
    if tuple(reference.shape) != mesh.shape:
        raise ValueError("mass reference and wing shape differ")
    void, walls = pockets.masks(reference)
    volumes = _volumes(mesh)
    budget = Budget.from_cells(
        volumes,
        _dry_density(reference),
        void,
        options.get("volume_fraction"),
        options.get("mass_fraction"),
        options.get("mass_limit_kg"),
    )
    if not budget.is_mass:
        raise ValueError("missing declared wing mass budget")
    ids = data["cell_ids"]
    required = retained(mesh.shape, config.get("spars", ()), config.get("ribs", ())) | walls
    if "protected" in data:
        flags = data["protected"]
        if flags.dtype != bool or flags.shape != ids.shape:
            raise ValueError("invalid protection in mass-constrained wing")
        required[ids] |= flags
    if saved is not None or raw is not None:
        budget.verify_record(required, saved)
    actual = float((volumes * _dry_density(c))[ids].sum())
    if (
        void[ids].any()
        or not budget.within(ids)
        or actual > budget.limit + 1e-10 * budget.reference
    ):
        raise ValueError("wing cut exceeds its declared physical mass budget or fills a cavity")
    return dict(
        **budget.mass_record(required),
        binary_mass_kg=actual,
        binary_mass_fraction=actual / budget.reference,
    )


def _check_masks(path, mesh, compact, data, required):
    """Check optional full-envelope masks without loading density or force histories."""
    ids = compact.cell_ids
    flags = data["protected"] if "protected" in data else None
    if flags is not None and (
        flags.dtype != bool or flags.shape != ids.shape or not flags[required[ids]].all()
    ):
        raise ValueError("wing design has invalid protected cells")
    if path.is_file():
        kept = np.zeros(len(mesh.cells), dtype=bool)
        kept[ids] = True
        with np.load(path, allow_pickle=False) as history:
            for key, allowed in (("protected", kept), ("void", ~kept)):
                if key not in history:
                    continue
                mask = history[key]
                if mask.dtype != bool or mask.shape != kept.shape or not allowed[mask].all():
                    raise ValueError(f"wing cut violates its original {key} mask")
                if (
                    key == "protected"
                    and flags is not None
                    and not np.array_equal(mask[ids], flags)
                ):
                    raise ValueError("wing design and history disagree on protected cells")


def archived_cut(c, mesh, design, data):
    """Check the declared design constraints and reconstruct its compact mesh.

    Geometry-only exports omit run sidecars. A complete run can carry extra
    constraints in its configuration and full-envelope protection masks.
    The caller verifies the point coordinates at the original incidence.
    """
    folder = Path(design)
    status = folder / "status.json"
    if status.is_file():
        record = json.loads(status.read_text())
        if not isinstance(record, dict) or record.get("status") != "complete":
            raise ValueError("expected a completed wing design")
    path = folder / "case.json"
    config = json.loads(path.read_text()) if path.is_file() else {"kind": "wing-design"}
    if (
        not isinstance(config, dict)
        or config.get("kind") != "wing-design"
        or not isinstance(config.get("design", {}), dict)
    ):
        raise ValueError("expected a wing-design configuration")
    if len(set(data.files)) != len(data.files) or not {
        "points",
        "cells",
        "node_ids",
        "cell_ids",
    }.issubset(data.files):
        raise ValueError("need unique wing geometry arrays with original node and cell IDs")
    options = config.get("design", {})
    spars, ribs = config.get("spars", ()), config.get("ribs", ())
    compact = validate_cut(
        c,
        mesh,
        data["node_ids"],
        data["cell_ids"],
        spars=spars,
        ribs=ribs,
        boundary=options.get("boundary", "require"),
    )
    cells = data["cells"]
    if cells.dtype.kind not in "iu" or not np.array_equal(cells, compact.cells):
        raise ValueError("design does not match wing geometry")
    if options.get("volume_fraction") is not None:
        _check_volume(mesh, compact.cell_ids, options["volume_fraction"])
    check_mass(c, mesh, folder, data, config)
    _check_masks(folder / "evolution.npz", mesh, compact, data, retained(mesh.shape, spars, ribs))
    return compact
