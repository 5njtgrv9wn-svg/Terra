"""Resolve signed stresses, strains and elastic work in a saved wing's material axes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .materials import Material
from .mesh import compact_mesh, wing
from .solid import Solid
from .solid_hex import N, strain_mode

_COMPONENTS = ("11", "22", "33", "12", "23", "13")


def _law(record):
    """Read the archived numerical law even if today's catalog has changed."""
    build = {"isotropic": Material.isotropic, "orthotropic": Material.orthotropic}
    law = build[record["model"]](id=record["id"], **record["si"])
    saved = np.asarray(record["stiffness_Pa"])
    if saved.shape != (6, 6) or not np.allclose(saved, law.stiffness(), rtol=1e-11, atol=0):
        raise ValueError("archived stiffness and elastic constants disagree")
    return law


def _restore(case, meta, data):
    """Verify original logical IDs before interpreting the through-thickness index."""
    full = wing(
        case["chord_m"],
        case["span_m"],
        case["alpha_deg"],
        case["shape"],
        cosine=case.get("cosine", 1.0),
        thickness_ratio=case.get("thickness_ratio", 0.12),
        section_thickness_scale=case.get("section_thickness_scale"),
    )
    mesh = compact_mesh(full, data["node_ids"], data["cell_ids"])
    points, cells = data["points"], data["cells"]
    if not np.array_equal(mesh.cells, cells) or not np.allclose(
        mesh.points, points, rtol=1e-12, atol=1e-14
    ):
        raise ValueError("wing geometry does not match saved cell IDs")
    spec = meta["material"]
    records = spec["materials"] if "materials" in spec else {spec["id"]: spec}
    laws = {k: _law(r) for k, r in records.items()}
    ids = data["material_ids"]
    if (
        ids.shape != (len(cells),)
        or set(ids) != set(laws)
        or any(key != value.id for key, value in laws.items())
    ):
        raise ValueError("archived wing material IDs disagree")
    nt = mesh.shape[2]
    layup = case["material"]
    layered = isinstance(layup, list)
    if layered and (len(layup) != nt or "orientations" not in data):
        raise ValueError("layered wing requires saved material orientations")
    axes = data.get("orientations")
    if axes is not None and axes.shape != (len(cells), 3, 3):
        raise ValueError("invalid wing material orientations")
    # Check the case angle independently of the archived frame. At zero
    # incidence local 1 points along span and local 2 points towards the nose.
    a = np.deg2rad(case["alpha_deg"])
    ca, sa = np.cos(a), np.sin(a)
    for k in range(nt):
        group = mesh.cell_ids % nt == k
        entry = layup[k]["material"] if layered else layup
        name = entry["id"] if isinstance(entry, dict) else entry.strip().casefold()
        if not group.any() or not np.all(ids[group] == name):
            raise ValueError("saved material does not match wing layer")
        expected = np.eye(3)
        if layered:
            angle = np.deg2rad(layup[k]["angle_deg"])
            c, s = np.cos(angle), np.sin(angle)
            expected = [[-ca * s, -ca * c, sa], [c, -s, 0], [sa * s, sa * c, ca]]
        if axes is not None and not np.allclose(axes[group], expected, rtol=0, atol=1e-12):
            raise ValueError("saved material axes disagree with wing layer")
    # The displaced-fluid correction scales inertia only. Recover the same
    # brick formulation as the archived run. Older linear cases used enhanced
    # strains exclusively and omitted this switch from both files.
    enhanced = case.get("enhanced_strain")
    if enhanced is None:
        enhanced = True
    try:
        mode = strain_mode(meta.get("enhanced_strain", enhanced))
        if mode != strain_mode(enhanced):
            raise ValueError("mismatched mode")
    except ValueError as exc:
        raise ValueError("inconsistent enhanced_strain flag in wing archive") from exc
    solid = Solid(points, cells, [laws[i] for i in ids], [], orientations=axes, enhanced=enhanced)
    volume = data["volume"]
    if (
        volume.shape != solid.volumes.shape
        or not np.allclose(volume, solid.volumes, rtol=1e-10, atol=0)
        or not np.isclose(solid.mass, meta["structural_mass_kg"], rtol=1e-10, atol=0)
    ):
        raise ValueError("archived wing volume or mass mismatch")
    return solid, mesh.cell_ids


def _local(field, axes, engineering=False):
    """Transform a batch of symmetric tensors. Only strain uses doubled shears."""
    if axes is None:
        return field
    if engineering:
        field = field * [1, 1, 1, 0.5, 0.5, 0.5]
    tensor = field[..., [[0, 3, 5], [3, 1, 4], [5, 4, 2]]]
    q = axes[:, None]
    local = q.swapaxes(-1, -2) @ tensor @ q
    values = local[..., [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
    if engineering:
        values[..., 3:] *= 2
    return values


def _stats(values, weights):
    return dict(
        mean=np.average(values, axis=0, weights=weights).tolist(),
        rms=np.sqrt(np.average(values**2, axis=0, weights=weights)).tolist(),
        min=values.min(axis=0).tolist(),
        max=values.max(axis=0).tolist(),
    )


def _recover(solid, u, shape, original, saved_density):
    strain, stress, w = solid.gauss(u)
    strain = _local(strain, solid.orientations, engineering=True)
    stress = _local(stress, solid.orientations)
    terms = 0.5 * stress * strain
    density = terms.sum(axis=-1)
    energy = (density * w).sum(axis=1)
    if (
        saved_density.shape != energy.shape
        or not np.isfinite(energy).all()
        or not np.allclose(energy, saved_density * solid.volumes, rtol=1e-8, atol=0)
    ):
        raise ValueError("recovered and stored cell energies disagree")
    mass = solid.volumes * np.array([m.density for m in solid.materials])
    total_mass = float(mass.sum())
    total = float(energy.sum())

    def totals(sel):
        value = float(energy[sel].sum())
        kg = float(mass[sel].sum())
        return dict(
            cells=int(sel.sum()),
            volume_m3=float(solid.volumes[sel].sum()),
            mass_kg=kg,
            mass_fraction=kg / total_mass,
            elastic_J=value,
            energy_fraction=value / total if total > 0 else None,
        )

    layers = []
    materials = {}
    ids = np.array([m.id for m in solid.materials])
    for key in np.unique(ids):
        materials[str(key)] = dict(layers=[], **totals(ids == key))
    for k in range(shape[2]):
        sel = original % shape[2] == k
        rows = np.flatnonzero(sel)
        name = str(ids[rows[0]])
        materials[name]["layers"].append(k)
        axes = np.eye(3) if solid.orientations is None else solid.orientations[rows[0]]
        s, e = stress[sel].reshape(-1, 6), strain[sel].reshape(-1, 6)
        weights = w[sel].ravel()

        def location(index, rows=rows):
            i, q = divmod(int(index), len(N))
            j = int(rows[i])
            cell = int(original[j])
            return dict(
                cell=j,
                original_cell=cell,
                ijk=list(map(int, np.unravel_index(cell, shape))),
                gauss=q,
                xyz_m=(N[q] @ solid.points[solid.cells[j]]).tolist(),
            )

        peaks = {}
        for i, key in enumerate(_COMPONENTS):
            p = np.argmax(abs(s[:, i]))
            peaks[key] = dict(signed_Pa=float(s[p, i]), **location(p)) if s[p, i] else None
        d = density[sel].ravel()
        p = d.argmax()
        peak = None
        if d[p] > 0:
            peak = dict(
                J_m3=float(d[p]), stress_Pa=s[p].tolist(), strain=e[p].tolist(), **location(p)
            )
        layers.append(
            dict(
                layer=k,
                material=name,
                axes_global=axes.T.tolist(),
                **totals(sel),
                stress_Pa=_stats(s, weights),
                strain=_stats(e, weights),
                signed_elastic_terms_J=np.einsum("eqi,eq->i", terms[sel], w[sel]).tolist(),
                peak_stress=peaks,
                peak_energy_density=peak,
            )
        )
    return dict(
        components=list(_COMPONENTS),
        cells=len(original),
        volume_m3=float(solid.volumes.sum()),
        mass_kg=total_mass,
        elastic_J=total,
        materials=materials,
        layers=layers,
    )


def report(run_dir, step=None):
    """Summarize one saved physical step of a completed flexible wing run.

    The default is the last stored frame. See docs/ply.md for axis conventions,
    signed component terms, Gauss point locations and limits of interpretation.
    """
    path = Path(run_dir)
    case = json.loads((path / "case.json").read_text())
    status = json.loads((path / "status.json").read_text())
    if case.get("kind", "wing") != "wing" or status["status"] != "complete":
        raise ValueError("use a completed flexible wing run")
    if case.get("mount") is not None and case.get("modes") == 0:
        raise ValueError("rigid support motion has no ply stress or strain. Use terra response")
    if case.get("mechanics", "linear") != "linear":
        raise ValueError("ply requires a linear wing run with small strains and stresses")
    meta = json.loads((path / "metadata.json").read_text())
    dt = meta["lattice_dt_s"]
    if not 0 < dt < np.inf:
        raise ValueError("invalid archived lattice time step")
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        steps = data["step"]
        if (
            steps.ndim != 1
            or not steps.size
            or steps.dtype.kind not in "iu"
            or steps[0] < 1
            or np.any(steps[1:] <= steps[:-1])
        ):
            raise ValueError("expected ordered wing snapshots")
        if step is None:
            step = int(steps[-1])
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step not in steps:
            raise ValueError(f"choose a saved physical step from {steps.tolist()}")
        frame = int(np.searchsorted(steps, step))
        solid, original = _restore(case, meta, data)
        key = "u_elastic" if case.get("support_motion") == "rotating" else "u"
        u, density = data[key], data["energy_density"]
        if u.shape != (steps.size, *solid.points.shape) or density.shape != (
            steps.size,
            len(original),
        ):
            raise ValueError("wing snapshot dimensions disagree")
        result = _recover(solid, u[frame], case["shape"], original, density[frame])
    for layer in result["layers"]:
        spec = case["material"]
        layer["angle_deg"] = spec[layer["layer"]]["angle_deg"] if isinstance(spec, list) else None
    result.update(
        step=int(step),
        time_s=int(step) * dt,
        enhanced_strain=solid.enhanced,
        note="Zero-based layers from lower skin to upper skin. Local engineering strains, "
        "volume-weighted means and Gauss point extrema. Dry solid mass and strain energy "
        "exclude mount and fluid. Signed component terms can be negative. No strength check.",
    )
    return result
