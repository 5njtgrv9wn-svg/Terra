"""Assign homogeneous or through-thickness material and axes to wing cells."""

from __future__ import annotations

import numpy as np

from .materials import get_material
from .solid import Solid


def clamped_wing(case, mesh):
    """Physical mass and stiffness before any fluid-inertia correction.

    A single material uses global axes. For a list, one row describes each
    layer from lower skin to upper skin. Angle zero points along the span,
    a positive angle tilts the first material direction towards the nose.
    """
    layers = case.material
    root = mesh.nodes("root")
    enhanced = getattr(case, "mechanics", "linear") != "finite"
    if getattr(case, "enhanced_strain", None) is not None:
        enhanced = case.enhanced_strain
    if not isinstance(layers, list):
        return Solid(mesh.points, mesh.cells, get_material(layers), root, enhanced=enhanced)
    if len(layers) != case.shape[2]:
        raise ValueError("supply one material entry per through-thickness layer")
    laws, axes, ids = [], [], {}
    alpha = np.deg2rad(case.alpha_deg)
    # At zero angle the material frame is [span, -chord, normal].
    chord = np.array([np.cos(alpha), 0.0, -np.sin(alpha)])
    normal = np.array([np.sin(alpha), 0.0, np.cos(alpha)])
    span = np.array([0.0, 1.0, 0.0])
    for row in layers:
        if not isinstance(row, dict) or set(row) != {"material", "angle_deg"}:
            raise ValueError("each wing layer requires material and angle_deg")
        law = get_material(row["material"])
        if law.id in ids and law != ids[law.id]:
            raise ValueError("the same material ID has inconsistent properties")
        ids[law.id] = law
        theta = np.deg2rad(row["angle_deg"])
        if np.ndim(theta) or not np.isfinite(theta):
            raise ValueError("finite layer angle required")
        e1 = span * np.cos(theta) - chord * np.sin(theta)
        axes.append(np.column_stack([e1, np.cross(normal, e1), normal]))
        laws.append(law)
    ids = np.arange(len(mesh.cells)) if mesh.cell_ids is None else mesh.cell_ids
    through = ids % case.shape[2]
    return Solid(
        mesh.points,
        mesh.cells,
        [laws[k] for k in through],
        root,
        orientations=np.array(axes)[through],
        enhanced=enhanced,
    )


def physical_density(solid):
    return np.fromiter((m.density for m in solid.materials), dtype=float, count=len(solid.cells))


def material_records(solid):
    records = {}
    for m in solid.materials:
        if m.id not in records:
            records[m.id] = m.as_dict()
    return records


def material_summary(solid):
    records = material_records(solid)
    if len(records) == 1:
        return next(iter(records.values()))
    return dict(
        name="Layered wing",
        condition=" / ".join(m["name"] for m in records.values()),
        materials=records,
    )
