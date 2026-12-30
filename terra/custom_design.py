"""Redistribute material in a user-supplied, force-loaded Hex8 solid."""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components

from .design import DesignControls, _design_loop
from .mesh import boundary_faces
from .solid_archive import nodal_loads, read_archive
from .statics import _analytic_model, _patch_loads
from .topology import face_graph


def _surface_nodes(solid, faces):
    """Reject interior or nonexistent quads before reserving a surface."""
    if faces.ndim != 2 or faces.shape[1] != 4 or faces.dtype.kind not in "iu":
        raise ValueError("protected_faces must contain four integer node IDs per face")
    exterior = {tuple(row) for row in np.sort(boundary_faces(solid.cells), axis=1)}
    if any(tuple(row) not in exterior for row in np.sort(faces, axis=1)):
        raise ValueError("each protected_faces row must match an exterior Hex8 face")
    return np.unique(faces)


def _from_npz(run, source, material):
    """Accept a solid input or one of Terra's saved solid result arrays."""
    solid, forces, extra = read_archive(run, source, material)
    protected = extra.get("protected", np.zeros(len(solid.cells), dtype=bool))
    if "protected_faces" in extra:
        nodes = _surface_nodes(solid, extra["protected_faces"])
        protected |= np.isin(solid.cells, nodes).any(axis=1)
    return solid, forces, protected


def _from_patches(geometry, material, supports, loads, load_cases, protect_patches):
    if not isinstance(geometry, dict) or not isinstance(supports, dict) or material is None:
        raise ValueError("specify geometry, material and supports as for a solid case")
    if (loads is None) == (load_cases is None):
        raise ValueError("supply either simultaneous loads or independent load_cases")
    cases = [loads] if loads is not None else load_cases
    if (
        not isinstance(cases, list)
        or not cases
        or any(not isinstance(rows, list) or not rows for rows in cases)
    ):
        raise ValueError("each load case must be a nonempty list of patch loads")
    if not isinstance(protect_patches, (list, tuple)) or not all(
        isinstance(name, str) for name in protect_patches
    ):
        raise ValueError("protect_patches must list patch names")
    mesh, solid = _analytic_model(geometry, material, supports)
    forces = np.stack([_patch_loads(mesh, rows) for rows in cases])
    # A patch can contain nodes where opposing pressures cancel exactly.
    names = {row["patch"] for rows in cases for row in rows}
    names.update(protect_patches)
    protected = np.isin(solid.cells, mesh.nodes(*names)).any(axis=1)
    return solid, nodal_loads(forces, solid), protected


def solid_design(
    run,
    *,
    geometry,
    design,
    source=None,
    seed=None,
    material=None,
    supports=None,
    loads=None,
    load_cases=None,
    protect_patches=(),
    protected_cells=(),
):
    """Optimize mean static compliance while preserving all load attachments.

    For NPZ geometry, use force_N shaped (n,3) or (cases,n,3). On a named
    mesh, loads are simultaneous and load_cases is a list of such lists.
    This uses the same SI conventions as terra.statics.run_static.
    """
    control = DesignControls(**design)
    if geometry == "npz":
        if (
            source is None
            or any(v is not None for v in (supports, loads, load_cases))
            or protect_patches
        ):
            raise ValueError(
                "supply supports, loads and protected surfaces in a single --source NPZ"
            )
        solid, force, protected = _from_npz(run, source, material)
    else:
        if source is not None:
            raise ValueError("--source requires geometry set to npz")
        solid, force, protected = _from_patches(
            geometry, material, supports, loads, load_cases, protect_patches
        )

    if not force[:, ~solid.fixed].any():
        raise ValueError("at least one case must load a free degree of freedom")
    ids = np.asarray(protected_cells)
    if ids.ndim != 1 or (
        ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(solid.cells))
    ):
        raise ValueError("protected_cells must list zero-based cell IDs in the envelope")
    protected[ids.astype(np.intp)] = True
    loaded = np.any(force != 0, axis=(0, 2))
    attached = loaded | solid.fixed.any(axis=1)
    protected |= attached[solid.cells].any(axis=1)
    # A connected design cannot be cut from an envelope tied by only an
    # edge or point, even when its uncut stiffness happens to factor.
    parts = connected_components(face_graph(solid.cells), directed=False, return_labels=False)
    if parts != 1:
        raise ValueError(
            "use a single face-connected envelope, with separate runs for disjoint parts"
        )
    fraction = float(solid.volumes[protected].sum() / solid.volumes.sum())
    if control.volume_fraction is not None and (
        protected.all() or control.volume_fraction <= fraction
    ):
        raise ValueError(
            f"protected cells require volume fraction {fraction:.8g}, "
            "leaving no design volume within the specified budget"
        )
    run.metadata.update(
        load_case_count=len(force),
        applied_N=force.sum(axis=1),
        applied_moment_Nm=np.cross(solid.points, force).sum(axis=1),
        loaded_nodes=int(loaded.sum()),
        fixed_components=int(solid.fixed.sum()),
        protected_volume_fraction=fraction,
    )
    # Without an FSI replay the controller only needs points and connectivity.
    result = _design_loop(run, solid, solid, protected, control, lambda _: (force, {}), seed=seed)
    record = run.metadata["material"]
    if "materials" in record:
        record["name"] = "Multi-material solid"
    return result
