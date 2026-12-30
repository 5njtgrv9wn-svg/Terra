"""Compare two compact composite wing designs using three saved load vectors.

A completed cases/wing-composite.json is required. The only solves are static
structural designs. Pass --audit to read both existing results without solving.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.cli import execute
from terra.materials import get_material
from terra.output import save_json, sha256
from terra.wing import WingCase
from terra.wing_cut import archived_cut


def _json(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def _complete(folder):
    if _json(folder, "status").get("status") != "complete":
        raise ValueError(f"need completed run in {folder}")


def _match(a, b, what):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=1e-8, atol=0):
        raise ValueError(f"disagreement in {what}")


def _source(folder):
    _complete(folder)
    case = _json(folder, "case")
    original = Path(__file__).resolve().parents[1] / "cases/wing-composite.json"
    if case != json.loads(original.read_text()):
        raise ValueError("expected the unmodified cases/wing-composite.json")
    case.pop("kind")
    return WingCase(**case)


def _recipe(name):
    cap = dict(mass_fraction=0.97) if name == "mass" else dict(volume_fraction=0.68)
    return dict(
        kind="wing-design", first_step=7600, design=dict(**cap, iterations=3, filter_radius_m=0.006)
    )


def _volumes(points, cells):
    """Trapezoidal cross-section times span, for this untwisted extrusion only."""
    p = points[cells]
    area_vector = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])
    mean_edge = 0.5 * ((p[:, 4] - p[:, 0]) + (p[:, 5] - p[:, 1]))
    return np.einsum("ij,ij->i", area_vector, mean_edge)


def _cut(folder, c, mesh, protected, reference, forces, volume, mass, digest):
    _complete(folder)
    section = _recipe(folder.name)
    cfg = _json(folder, "case")
    meta = _json(folder, "metadata")
    s = _json(folder, "summary")
    if cfg != section or meta["steps"] != [7600, 7800, 8000] or meta["load_sha256"] != digest:
        raise ValueError("inconsistent loads, time selection or design controls")
    with np.load(folder / "binary.npz") as z, np.load(folder / "evolution.npz") as h:
        m = archived_cut(c, mesh, folder, z)
        ids = m.cell_ids
        if not (
            np.array_equal(z["points"], m.points)
            and np.array_equal(z["material_ids"], reference["material_ids"][ids])
            and np.array_equal(z["orientations"], reference["orientations"][ids])
            and np.array_equal(h["protected"], protected)
            and np.array_equal(z["protected"], protected[ids])
            and np.array_equal(h["final_loads"], forces)
        ):
            raise ValueError("original geometry, material axes, protections or loads changed")
        full = np.zeros_like(forces)
        full[:, m.node_ids] = z["loads"]
        if not np.array_equal(full, forces):
            raise ValueError("lost load on compact mesh")
        _match(z["volume"], volume[ids], "physical cell volumes")
        rho = h["density"]
        if (
            rho.shape != (4, len(volume))
            or np.any(rho[:, protected] != 1)
            or not ((rho >= 0) & (rho <= 1)).all()
        ):
            raise ValueError("invalid fractional design history")
        if folder.name == "mass":
            _match(h["cell_mass_kg"], mass, "physical cell mass")
            costs = mass
            cap = section["design"]["mass_fraction"]
        else:
            costs = volume
            cap = section["design"]["volume_fraction"]
        _match(rho @ costs / costs.sum(), np.full(4, cap), "fractional design constraint")
        comp = 2 * (z["energy_density_by_case"] @ volume[ids])
        _match(comp, s["binary_case_compliance_J"], "twice the integrated strain energy")
        _match(comp.mean(), s["binary_compliance_J"], "mean static compliance")
        k = s["binary_field_case_zero_based"]
        _match(comp[k], (z["displacement"] * z["loads"][k]).sum(), "work of saved load")
    actual = float(mass[ids].sum())
    _match(np.mean(s["full_case_compliance_J"]), s["full_compliance_J"], "uncut compliance")
    if folder.name == "mass":
        if s["mass_budget"] != meta["mass_budget"]:
            raise ValueError("inconsistent summary and metadata mass limits")
        _match(actual / mass.sum(), s["binary_mass_fraction"], "dry mass fraction")
        _match(actual + s["binary_mass_headroom_kg"], cap * mass.sum(), "dry mass headroom")
    _match(
        [volume[ids].sum() / volume.sum(), actual, mass.sum()],
        [s["binary_volume_fraction"], s["binary_mass_kg"], s["full_mass_kg"]],
        "reconstructed cut",
    )
    return (
        dict(
            input=section,
            cells=len(ids),
            volume_fraction=s["binary_volume_fraction"],
            mass_kg=actual,
            mass_fraction=actual / mass.sum(),
            fractional_compliance_J=s["final_compliance_J"],
            compliance_J=s["binary_compliance_J"],
            case_compliance_J=s["binary_case_compliance_J"],
            compliance_relative_to_full=s["binary_compliance_J"] / s["full_compliance_J"],
            repair_iterations=s["binary_surface"]["iterations"],
            sha256={
                f: sha256(folder / f)
                for f in ("case.json", "summary.json", "evolution.npz", "binary.npz")
            },
        ),
        ids,
        s["full_case_compliance_J"],
    )


def audit(source, out):
    """Reconstruct masses, match the original IDs and reconcile work with cell energy."""
    source, out = Path(source), Path(out)
    c = _source(source)
    mesh = c.structural_geometry
    ids = np.arange(len(mesh.cells))
    ijk = np.column_stack(np.unravel_index(ids, c.shape))
    protected = ((ijk == 0) | (ijk == np.array(c.shape) - 1)).any(axis=1)
    path = source / "fields.npz"
    digest = sha256(path)
    volume = _volumes(mesh.points, mesh.cells)
    records = {}
    cells = {}
    original = None
    with np.load(path) as ref:
        if not (
            np.array_equal(ref["cell_ids"], ids)
            and np.array_equal(ref["node_ids"], np.arange(len(mesh.points)))
            and np.array_equal(ref["points"], mesh.points)
            and np.array_equal(ref["cells"], mesh.cells)
            and np.array_equal(ref["step"][-3:], [7600, 7800, 8000])
        ):
            raise ValueError("need the uncut reference and the last three selected frames")
        _match(ref["volume"], volume, "reference cell volumes")
        names = np.array([layer["material"] for layer in c.material])[ijk[:, 2]]
        if not np.array_equal(ref["material_ids"], names):
            raise ValueError("wrong layer assignments")
        rho = {name: get_material(name).density for name in np.unique(names)}
        mass = np.array([rho[key] for key in names]) * volume
        _match(mass.sum(), _json(source, "metadata")["structural_mass_kg"], "dry mass")
        fields = ref["force"][-3:]
        for name in ("mass", "volume"):
            records[name], cells[name], full = _cut(
                out / name, c, mesh, protected, ref, fields, volume, mass, digest
            )
            if original is not None:
                _match(full, original, "uncut comparison")
            original = full
    return dict(
        scope="Three static end-equilibrium load vectors from one coupled wing, equal weights",
        source_case_sha256=sha256(source / "case.json"),
        source_fields_sha256=digest,
        steps=[7600, 7800, 8000],
        envelope=dict(
            cells=len(ids),
            volume_m3=volume.sum(),
            mass_kg=mass.sum(),
            density_kg_m3=rho,
            protected_cells=int(protected.sum()),
            protected_volume_fraction=volume[protected].sum() / volume.sum(),
            protected_mass_kg=mass[protected].sum(),
            protected_mass_fraction=mass[protected].sum() / mass.sum(),
            case_compliance_J=original,
            compliance_J=float(np.mean(original)),
        ),
        cuts=records,
        extra_original_cell_ids_in_mass=np.setdiff1d(cells["mass"], cells["volume"]).tolist(),
        extra_original_cell_ids_in_volume=np.setdiff1d(cells["volume"], cells["mass"]).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="parent directory for both designs")
    parser.add_argument(
        "--audit", action="store_true", help="check an existing comparison without solving"
    )
    args = parser.parse_args()
    if not args.audit:
        _source(args.source)
        args.out.mkdir(parents=True, exist_ok=False)
        for key in ("mass", "volume"):
            execute(_recipe(key), args.out / key, source=args.source)
    record = audit(args.source, args.out)
    if not args.audit:
        save_json(args.out / "comparison.json", record)
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
