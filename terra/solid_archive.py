"""Exchange full-material solid meshes, supports and independent nodal loads."""

from __future__ import annotations

import json

import numpy as np

from .materials import catalog, get_material
from .output import sha256
from .solid import Solid
from .solid_hex import strain_mode


def material_arrays(solid):
    """Store each distinct law once and preserve the material of every cell.

    The Python constructors allow several different laws with default ID
    "custom". Assign archive-local IDs to those laws in first-use order.
    """
    known = catalog()
    reserved = set(known) | {m.id.strip().casefold() for m in solid.materials}
    anonymous, laws, ids = {}, {}, []
    suffix = 2
    for m in solid.materials:
        key = m.id
        if key == "custom" and m.family == "custom":
            if m not in anonymous:
                if anonymous:
                    while f"custom-{suffix}" in reserved:
                        suffix += 1
                    key = f"custom-{suffix}"
                    suffix += 1
                anonymous[m] = key
            key = anonymous[m]
        previous = laws.setdefault(key, m)
        if previous is not m and previous != m:
            raise ValueError(
                f"distinct material records share ID {key!r}. Give each law its own ID"
            )
        ids.append(key)
    arrays = dict(material_ids=np.asarray(ids), enhanced=solid.enhanced)
    if solid.orientations is not None:
        arrays["orientations"] = solid.orientations
    custom = []
    for key, m in laws.items():
        if m.family == "custom":
            spec = dict(id=key, name=m.name, model=m.model, condition=m.condition, si=m.properties)
            get_material(spec)  # Apply the same ID and SI checks as the reader.
            custom.append(spec)
        elif known.get(key) != m:
            raise ValueError(
                f"cannot archive {key!r} by engineering catalog ID. "
                "Supply a custom SI law with a distinct ID"
            )
    if custom:
        arrays["custom_materials_json"] = json.dumps(custom, allow_nan=False)
    return arrays


def _materials(data, count, old_metadata):
    if "material_ids" not in data:
        raise ValueError("supply material in the case or material_ids in --source")
    ids = data["material_ids"]
    if ids.shape != (count,) or ids.dtype.kind != "U":
        raise ValueError("material_ids must be a vector of Unicode IDs in cell order")
    records = []
    if "custom_materials_json" in data:
        encoded = np.asarray(data["custom_materials_json"])
        if encoded.shape or encoded.dtype.kind != "U":
            raise ValueError("custom_materials_json must be a Unicode scalar")
        records = json.loads(encoded.item())
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            raise ValueError("custom_materials_json must encode a list of material objects")
    elif old_metadata:
        # Early design runs recorded custom laws only in metadata.json.
        m = old_metadata["material"]
        for record in m["materials"].values() if "materials" in m else [m]:
            if record["family"] == "custom":
                records.append({k: record[k] for k in ("id", "name", "condition", "model", "si")})
    laws = {}
    for record in records:
        law = get_material(record)
        if law.id in laws:
            raise ValueError("repeated custom material ID")
        laws[law.id] = law
    for key in np.unique(ids):
        if key not in laws:
            laws[key] = get_material(key)
    return [laws[key] for key in ids]


def archive_solid(data, material=None, *, old_metadata=None):
    """Rebuild a linear solid. Prior design metadata is for legacy reporting only."""
    points, cells, axes = data["points"], data["cells"], data.get("orientations")
    for key, array in (("points", points), ("orientations", axes)):
        if array is not None and array.dtype.kind not in "fiu":
            raise ValueError(f"{key} must contain real numbers")
    if cells.ndim != 2 or cells.shape[1] != 8:
        raise ValueError("cells must be an (m,8) array of integer Hex8 node indices")
    law = (
        get_material(material)
        if material is not None
        else _materials(data, len(cells), old_metadata)
    )
    enhanced = True
    if "enhanced" in data:
        value = np.asarray(data["enhanced"])
        if value.shape or value.dtype.kind not in "bU":
            raise ValueError("enhanced must be a Boolean scalar or 'centered'")
        enhanced = strain_mode(value.item())
    elif old_metadata:
        cfg = old_metadata.get("case", {})
        enhanced = cfg.get("enhanced_strain")
        if enhanced is None:
            enhanced = cfg.get("mechanics", "linear") != "finite"
    return Solid(points, cells, law, data["fixed"], orientations=axes, enhanced=enhanced)


def nodal_loads(force, solid):
    force = np.asarray(force)
    if force.ndim == 2:
        force = force[None]
    if (
        force.ndim != 3
        or not len(force)
        or force.shape[1:] != solid.points.shape
        or force.dtype.kind not in "fiu"
        or not np.isfinite(force).all()
    ):
        raise ValueError("expected finite nodal loads shaped (n,3) or (cases,n,3)")
    return force.astype(float, copy=False)


def read_archive(run, source, material):
    """Read either a mesh input, a static result or a cut design NPZ."""
    run.metadata["input_sha256"] = sha256(source)
    archive = np.load(source, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("--source must be an NPZ archive")
    with archive as data:
        if len(set(data.files)) != len(data.files):
            raise ValueError("repeated field in --source")
        missing = {"points", "cells", "fixed"}.difference(data.files)
        if missing:
            raise ValueError(f"missing solid array(s) in --source: {sorted(missing)}")
        keys = {"force_N", "force", "loads"}.intersection(data.files)
        if len(keys) != 1:
            raise ValueError("provide exactly one of force_N, force or loads in --source")
        key = keys.pop()
        if material is not None:
            run.metadata["material_override"] = "material_ids" in data
        solid = archive_solid(data, material)
        forces = nodal_loads(data[key], solid)
        run.metadata.update(load_array=key, load_case_count=len(forces))
        extra = {}
        if "protected" in data:
            mask = data["protected"]
            if mask.shape != (len(solid.cells),) or mask.dtype != bool:
                raise ValueError("protected must be a Boolean mask with one entry per cell")
            extra["protected"] = mask
        if "protected_faces" in data:
            extra["protected_faces"] = data["protected_faces"]
        for key, size in (("cell_ids", len(solid.cells)), ("node_ids", len(solid.points))):
            if key in data:
                ids = data[key]
                if (
                    ids.dtype.kind not in "iu"
                    or ids.shape != (size,)
                    or (ids < 0).any()
                    or len(np.unique(ids)) != size
                ):
                    raise ValueError(f"expected {size} unique nonnegative integer {key}")
                extra[key] = ids
        return solid, forces, extra
