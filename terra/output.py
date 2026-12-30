"""Keep the input, accepted time history and scientific fields together."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from xml.sax.saxutils import quoteattr

import numpy as np
import scipy


def _json(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value)} cannot be serialized")


def save_json(path, obj):
    dest = Path(path)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=_json) + "\n", encoding="utf-8"
    )
    os.replace(tmp, dest)


def numeric_history(path):
    """Load a numeric accepted history without keeping a Python object per value.

    A multi-domain wing can have hundreds of columns and millions of samples.
    The normal NumPy numeric reader parses from the file into the final layout.
    """
    with Path(path).open(encoding="utf-8", newline="") as f:
        names = next(csv.reader(f), [])
        if not all(names) or not names or len(names) != len(set(names)):
            raise ValueError("expected distinct nonempty numeric history columns")
        dtype = [(key, float) for key in names]
        values = np.loadtxt(f, delimiter=",", comments=None, dtype=dtype, ndmin=1)
    if not np.isfinite(values.view(float)).all():
        raise ValueError("nonfinite numeric history")
    return values


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 18), b""):
            h.update(block)
    return h.hexdigest()


def sources():
    root = Path(__file__).resolve().parent
    return {
        str(p.relative_to(root)): sha256(p)
        for p in sorted([*root.glob("*.py"), *root.glob("data/*.csv")])
    }


class Run:
    def __init__(self, destination, config):
        self.path = Path(destination)
        self.path.mkdir(exist_ok=False, parents=True)
        save_json(self.path / "case.json", config)
        self._start = perf_counter()
        self._history = None
        self.samples = 0
        self.metadata = dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            source_sha256=sources(),
        )

    def __enter__(self):
        self._file = (self.path / "history.csv").open("w", newline="", encoding="utf-8")
        self.status("running")
        return self

    def record(self, row):
        if self._history is None:
            self._history = csv.DictWriter(self._file, fieldnames=list(row))
            self._history.writeheader()
        self._history.writerow(row)
        self.samples += 1
        if self.samples == 1 or self.samples % 100 == 0:
            self._file.flush()
            self.status("running", latest=row)

    def status(self, status, **kwargs):
        save_json(
            self.path / "status.json",
            dict(
                status=status,
                samples=self.samples,
                elapsed_s=perf_counter() - self._start,
                **kwargs,
            ),
        )

    def __exit__(self, error, exc, tb):
        self._file.close()
        save_json(self.path / "metadata.json", self.metadata)
        if exc is not None:
            self.status(
                "failed",
                exception=error.__name__,
                error=str(exc),
                failed_iterations=getattr(exc, "history", None),
            )
        else:
            self.status("complete")


def write_vtu(
    path,
    solid,
    u,
    *,
    velocity=None,
    force=None,
    cell_data=None,
    computed=None,
    second_piola=None,
    kinematics_only=False,
    body_axes=False,
):
    """VTK UnstructuredGrid, eight-node hexes. Geometry is the reference mesh."""
    pfields = {"displacement_m": u}
    if velocity is not None:
        pfields["velocity_m_s"] = velocity
    if force is not None:
        pfields["applied_load_N"] = force
    if kinematics_only:
        if computed is not None or second_piola is not None:
            raise ValueError("kinematic output does not include elastic fields")
        cfields = dict(cell_data or {})
    else:
        fields = solid.fields(u) if computed is None else computed
        prefix = "body_" if body_axes else ""
        cfields = {
            (prefix + "stress_Pa" if second_piola is None else "cauchy_Pa"): fields.stress,
            (prefix + "strain" if second_piola is None else "green_strain"): fields.strain,
            "principal_Pa": fields.principal,
            "von_mises_Pa": fields.von_mises,
            "peak_von_mises_Pa": fields.peak_von_mises,
            "energy_J": fields.energy,
            "energy_density_Pa": fields.energy_density,
            **(cell_data or {}),
        }
        if second_piola is not None:
            cfields["second_piola_Pa"] = second_piola
        cfields["material_density_kg_m3"] = np.asarray([m.density for m in solid.materials])
        if solid.orientations is not None:
            cfields[prefix + "material_axis_1"] = solid.orientations[:, :, 0]
            cfields[prefix + "material_axis_2"] = solid.orientations[:, :, 1]
            tensor = fields.stress if second_piola is None else second_piola
            s = tensor[:, np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])]
            a = solid.orientations
            local = a.swapaxes(1, 2) @ s @ a
            name = "material_stress_Pa" if second_piola is None else "material_second_piola_Pa"
            cfields[name] = local[:, [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]

    write_hex_vtu(path, solid.points, solid.cells, pfields, cfields)


def write_hex_vtu(path, points, cells, pfields, cfields):
    """Write nodal and cell fields on a VTK-ordered reference hexahedral mesh."""
    n, m = len(points), len(cells)
    with Path(path).open("w", encoding="utf-8") as f:

        def group(tag, count, items):
            print(f"<{tag}>", file=f)
            for name, field in items.items():
                vals = np.asarray(field)
                if len(vals) != count or not np.isfinite(vals).all():
                    raise ValueError(f"invalid field {name}")
                vals = vals.reshape(count, -1)
                integer = vals.dtype.kind in "iub"
                dtype = "UInt8" if name == "types" else ("Int64" if integer else "Float64")
                print(
                    f'<DataArray type="{dtype}" Name={quoteattr(name)} '
                    f'NumberOfComponents="{vals.shape[1]}" format="ascii">',
                    file=f,
                )
                np.savetxt(f, vals, fmt="%d" if integer else "%.16g")
                print("</DataArray>", file=f)
            print(f"</{tag}>", file=f)

        print('<?xml version="1.0"?>', file=f)
        print('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">', file=f)
        print(f'<UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="{m}">', file=f)
        group("PointData", n, pfields)
        group("CellData", m, cfields)
        group("Points", n, {"points": points})
        group(
            "Cells",
            m,
            {
                "connectivity": cells,
                "offsets": np.arange(1, m + 1) * 8,
                "types": np.full(m, 12),
            },
        )
        print("</Piece></UnstructuredGrid></VTKFile>", file=f)
