"""Generate a self-contained peak-stress viewer for the five sealed wings.

No flow binary or source trajectories are required to open the archived
example. --pack instead reads the exact runs identified by the audit.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from terra.output import sha256
from terra.viewer import model, write_models
from tools.peak_example import ROOT, values
from tools.repair_feedback import metrics
from tools.repair_report import LABELS

DEFAULT = ROOT / "sealed-peaks.json"
AUDIT = ROOT / "sealed-feedback.json"
FILES = ("case.json", "metadata.json", "summary.json", "history.csv", "fields.npz", "envelope.npz")
NAMES = {k: f"{letter} · {label}" for letter, (k, label) in zip("ABCDE", LABELS.items())}
BUCKETS = 320
SAMPLE = np.dtype([("step", "<u4"), ("value", "<f8")])


def _channels(row):
    """Chart labels, units and SI-to-display factors. Stored values stay in SI."""
    out = {
        "cell_stress_Pa": ("Peak stress at each step", "kPa", 1e-3),
        "tip_z_m": ("Tip displacement", "mm", 1e3),
        "twist_deg": ("Tip twist", "°", 1),
        "min_separation_ratio": ("Minimum spacing ratio", "%", 100),
        "front_mean_Pa": ("Front mean pressure", "Pa", 1),
        "aft_mean_Pa": ("Aft mean pressure", "Pa", 1),
        "outer_work_J": ("Exterior work per step", "nJ", 1e9),
        "internal_work_J": ("Interior work per step", "nJ", 1e9),
        "front_work_J": ("Front work per step", "nJ", 1e9),
        "aft_work_J": ("Aft work per step", "nJ", 1e9),
        "work_J": ("Total work per step", "nJ", 1e9),
        "net_outer_J": ("Cumulative exterior work", "µJ", 1e6),
        "net_internal_J": ("Cumulative interior work", "µJ", 1e6),
        "CL": ("Lift coefficient", "", 1),
        "root_bending_Nm": ("Exterior bending moment", "mN·m", 1e3),
    }
    extra = sorted(set(row["chambers"]) - {"front", "aft"})
    if extra:
        out["extra_work_J"] = ("Extra air work per step", "pJ", 1e12)
        out["net_extra_J"] = ("Cumulative extra air work", "nJ", 1e9)
        for label in extra:
            out[label + "_mean_Pa"] = (label + " mean pressure", "Pa", 1)
            out[label + "_work_J"] = (label + " work per step", "pJ", 1e12)
    return out


def _inputs(row):
    name = row["folder"]
    if not isinstance(name, str) or name in ("", ".", "..") or any(c in name for c in "/\\:"):
        raise ValueError("expected a run directory basename")
    return {k: row[Path(k).stem + "_sha256"] for k in FILES}


def _check(actual, expected, name, atol=0.0):
    if np.shape(actual) != np.shape(expected) or not np.allclose(
        actual, expected, rtol=2e-11, atol=atol
    ):
        raise ValueError(f"inconsistent {name}")


def _anchors(row):
    return np.array(
        [1, row["peak"]["stress_step"], row["peak_tip_step"], row["least_gap_step"], row["steps"]]
    )


def _encode(x, anchors):
    """Keep both extrema within each bucket, plus the exact event samples."""
    if len(x) <= 2 * BUCKETS:
        keep = np.arange(len(x))
    else:
        ids = list(anchors - 1)
        for g in np.array_split(np.arange(len(x)), BUCKETS):
            ids.extend((g[x[g].argmin()], g[x[g].argmax()]))
        keep = np.unique(ids)
    data = np.empty(len(keep), dtype=SAMPLE)
    data["step"] = keep + 1
    data["value"] = x[keep]
    return base64.b64encode(zlib.compress(data.tobytes(), 9)).decode("ascii")


def _decode(encoded, anchors):
    data = np.frombuffer(zlib.decompress(base64.b64decode(encoded, validate=True)), dtype=SAMPLE)
    idx, x = data["step"].astype(np.int64), data["value"]
    if (
        not len(x)
        or not np.isfinite(x).all()
        or idx[0] != 1
        or idx[-1] != anchors[-1]
        or np.any(np.diff(idx) <= 0)
        or not np.isin(anchors, idx).all()
    ):
        raise ValueError("history does not include the exact peak and gap samples")
    return idx, x


def _record(path, row):
    # Only the raw quantities used in the charts and checks are read here.
    # In particular "_stream_work_J" is a different discretization of the
    # reaction, not a further fluid region to be added to the work.
    derived = {"internal_work_J", "extra_work_J", "net_outer_J", "net_internal_J", "net_extra_J"}
    keys = [
        "step",
        "time_s",
        "stress_cell_id",
        "stress_gauss",
        *(k for k in _channels(row) if k not in derived),
    ]
    with (path / "history.csv").open(encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
        if len(header) != len(set(header)) or not set(keys) <= set(header):
            raise ValueError("missing or duplicated history channel")
        h = np.loadtxt(
            f,
            delimiter=",",
            comments=None,
            ndmin=1,
            usecols=[header.index(k) for k in keys],
            dtype=[(k, float) for k in keys],
        )
    dt = json.loads((path / "metadata.json").read_text())["lattice_dt_s"]
    if (
        not np.isfinite(h.view(float)).all()
        or not np.isfinite(dt)
        or dt <= 0
        or not np.array_equal(h["step"], np.arange(1, row["steps"] + 1))
    ):
        raise ValueError("expected a complete finite history from step one")
    _check(h["time_s"], h["step"] * dt, "accepted time")
    chambers = tuple(row["chambers"])
    results = metrics(h, row["peak"], chambers)
    for k in ("peak_stress_s", "peak_tip_step", "peak_tip_s", "least_gap_step", "least_gap_s"):
        _check(results[k], row[k], k)
    for name in ("net_work_J", "absolute_work_J"):
        if set(results[name]) != set(row[name]):
            raise ValueError("incorrect number of fluid regions")
        for key, value in results[name].items():
            # A small signed residual may have lost digits to cancellation.
            tol = 1e-20 + 1e-12 * row["absolute_work_J"][key]
            _check(value, row[name][key], name, atol=tol)
    raw = {k: h[k] for k in keys}
    extra = [h[k + "_work_J"] for k in chambers if k not in ("front", "aft")]
    if extra:
        raw["extra_work_J"] = sum(extra)
        raw["net_extra_J"] = np.cumsum(raw["extra_work_J"])
    raw["internal_work_J"] = sum(h[k + "_work_J"] for k in chambers)
    _check(
        raw["internal_work_J"] + h["outer_work_J"],
        h["work_J"],
        "work from all chambers and exterior",
        atol=1e-19,
    )
    raw["net_internal_J"] = np.cumsum(raw["internal_work_J"])
    raw["net_outer_J"] = np.cumsum(h["outer_work_J"])
    return dt, {k: _encode(raw[k], _anchors(row)) for k in _channels(row)}


def _signature(record):
    payload = json.dumps(record, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _facts(row):
    e = row["peak"]
    return [
        ["Time", f"{row['peak_stress_s'] * 1e3:.5g} ms"],
        ["Peak von Mises", f"{e['peak_stress_Pa'] * 1e-3:.5g} kPa"],
        ["Original cell", str(e["stress_cell_id"])],
        ["Gauss point", str(e["stress_gauss"])],
        ["Physical step", f"{e['stress_step']:,}"],
        ["Structural mass", f"{row['mass_kg'] * 1e3:.5g} g"],
        ["Interior volumes", str(len(row["chambers"]))],
        ["Peak |tip z|", f"{row['peak_tip_m'] * 1e3:.5g} mm"],
        ["Minimum spacing", f"{row['min_separation']:.5%}"],
    ]


def _pack_one(path, row, key):
    source = _inputs(row)
    if {k: sha256(path / k) for k in FILES} != source:
        raise ValueError(f"source does not match the sealed study for {key}")
    meta = json.loads((path / "metadata.json").read_text())
    case = json.loads((path / "case.json").read_text())
    pockets = [p["name"] for p in case["pockets"]]
    gas_grids = {
        p["name"]: p["lattice"].get("time_scheme", "endpoint")
        for p in case["pockets"]
        if p.get("lattice")
    }
    if (
        len(pockets) != len(row["chambers"])
        or set(pockets) != set(row["chambers"])
        or gas_grids != {"front": "impulse", "aft": "impulse"}
        or case["steps"] != row["steps"]
        or meta["structural_mass_kg"] != row["mass_kg"]
    ):
        raise ValueError(f"wrong sealed geometry or clock for {key}")
    m = model(path, at_peak=True, section_forces=True)
    # Replace the default series by compact signed histories with the same
    # clock, including the sum of every interior volume at every step.
    del m["series"]
    m["name"] = NAMES[key]
    m["title"] = "Sealed wing at peak stress"
    m["facts"] = _facts(row)
    dt, curves = _record(path, row)
    record = dict(folder=path.name, source_sha256=source, display=m, dt_s=dt, curves=curves)
    return dict(record, display_sha256=_signature(record))


def pack(root, rows):
    """Read each complete accepted history and the simultaneous peak fields."""
    if set(rows) != set(NAMES):
        raise ValueError("expected all five sealed wings")
    # Materialize the widest record first, before retaining earlier models.
    return {k: _pack_one(Path(root) / rows[k]["folder"], rows[k], k) for k in reversed(NAMES)}


def _series(record, row, trace=None):
    specs = _channels(row)
    if set(specs) != set(record["curves"]):
        raise ValueError("incorrect series in sealed archive")
    anchors = _anchors(row)
    dt = record["dt_s"]
    if trace is not None:
        steps = np.asarray(trace["step"])
        if steps.ndim != 1 or np.any(np.diff(steps) <= 0) or not np.isin(anchors, steps).all():
            raise ValueError("incomplete study trace")
        _check(trace["time_s"], steps * dt, "study clock")
    _check(
        dt * anchors[1:4],
        [row[k] for k in ("peak_stress_s", "peak_tip_s", "least_gap_s")],
        "event times",
    )
    out = []
    events = {}
    history = {}
    for k, (label, unit, scale) in specs.items():
        idx, x = _decode(record["curves"][k], anchors)
        history[k] = x
        events[k] = x[np.searchsorted(idx, anchors)]
        if trace is not None and k in trace:
            _, a, b = np.intersect1d(idx, trace["step"], return_indices=True)
            _check(x[a], np.asarray(trace[k])[b], k + " study trace")
        out.append(
            dict(title=label, unit=unit, time=(idx * 1e3 * dt).tolist(), y=(x * scale).tolist())
        )
    for k, name, pos, op in (
        ("cell_stress_Pa", "peak_stress_Pa", 1, np.max),
        ("tip_z_m", "peak_tip_m", 2, lambda x: np.max(abs(x))),
        ("min_separation_ratio", "min_separation", 3, np.min),
    ):
        target = (row["peak"] if pos == 1 else row)[name]
        _check(op(history[k]), target, name)
        _check(op(events[k][pos : pos + 1]), target, name + " event")
    for name, part in row["chambers"].items():
        pressure = history[name + "_mean_Pa"]
        _check(pressure.max(), part["max_mean_Pa"], name + " maximum pressure")
        _check(pressure.min(), part["min_mean_Pa"], name + " minimum pressure")
    regions = tuple(row["chambers"])
    extra = [k for k in regions if k not in ("front", "aft")]
    _check(
        sum(events[k + "_work_J"] for k in regions),
        events["internal_work_J"],
        "internal work",
        atol=1e-19,
    )
    _check(
        events["outer_work_J"] + events["internal_work_J"],
        events["work_J"],
        "total work",
        atol=1e-19,
    )
    groups = dict(outer=["outer"], internal=regions)
    if extra:
        groups["extra"] = extra
        _check(
            sum(events[k + "_work_J"] for k in extra),
            events["extra_work_J"],
            "extra chamber work",
            atol=1e-19,
        )
    for name, parts in groups.items():
        net = sum(row["net_work_J"][k] for k in parts)
        scale = sum(row["absolute_work_J"][k] for k in parts)
        cumulative = history["net_" + name + "_J"]
        _check(cumulative[0], history[name + "_work_J"][0], name + " initial work", atol=1e-19)
        _check(cumulative[-1], net, name + " cumulative work", atol=1e-20 + 1e-11 * scale)
    return out


def _structure(m, row):
    """Check original IDs, the peak record and the integrated section fields."""
    e = row["peak"]
    ids = values(m["originalCells"])
    count = row["cell_count"]
    layers = np.asarray(row["layer_counts"])
    nx, ny = layers.shape
    s = m["sections"]
    nz = s["layers"]
    cell = np.flatnonzero(ids == e["stress_cell_id"])
    if (
        len(ids) != count
        or len(np.unique(ids)) != count
        or len(cell) != 1
        or ids.max() >= nx * ny * nz
        or len(s["y"]) != ny
        or not np.all(np.diff(s["y"]) > 0)
        or not np.array_equal(np.bincount(ids // nz, minlength=nx * ny).reshape(nx, ny), layers)
        or not np.array_equal(values(s["station"]), ids // nz % ny)
        or not np.array_equal(values(s["layer"]), ids % nz)
    ):
        raise ValueError("inconsistent original IDs or layout")
    x = values(m["points"])
    cells = values(m["cells"])
    u = values(m["u"])
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or u.shape != (1, *x.shape)
        or cells.shape != (count, 8)
        or cells.max() >= len(x)
        or not np.isfinite([x, u[0]]).all()
        or len(m["cellMaterials"]) != count
    ):
        raise ValueError("invalid sealed peak geometry")
    fields = {v["label"]: values(v["values"]) for v in m["fields"]}
    if len(fields) != 11 or any(
        v.shape != (1, count) or not np.isfinite(v).all() for v in fields.values()
    ):
        raise ValueError("expected eleven structural fields")
    stress = fields["Peak von Mises"][0]
    peak = fields["Peak stress over all steps"][0]
    steps = fields["Step of cell peak"][0]
    i = cell[0]
    if (
        not (stress.max() == stress[i] == peak[i] == np.float32(e["peak_stress_Pa"]))
        or np.any(peak < stress)
        or stress.min() < 0
        or steps[i] != e["stress_step"]
        or steps.min() < 1
        or steps.max() > row["steps"]
        or np.any(steps != np.floor(steps))
    ):
        raise ValueError("inconsistent stress peak or envelope")
    sections = [f for f in m["fields"] if "section" in f]
    if len(sections) != 3:
        raise ValueError("missing section actions")
    for field in sections:
        data = field["section"]
        raw = fields[field["label"]][0]
        sums = np.bincount(ids % (ny * nz), weights=raw, minlength=ny * nz).reshape(ny, nz)
        scale = np.bincount(ids % (ny * nz), weights=abs(raw), minlength=ny * nz).reshape(ny, nz)
        tol = 4 * np.finfo(np.float32).eps * scale + 1e-16
        _check(values(data["layers"]), sums[None], "layer contributions", atol=tol[None])
        _check(
            values(data["totals"]),
            sums.sum(axis=1)[None],
            "section actions",
            atol=tol.sum(axis=1)[None],
        )


def checked(data, rows, traces=None):
    """Validate and expand the portable display data in the study's layout order."""
    if set(rows) != set(NAMES) or set(data) != set(NAMES):
        raise ValueError("expected all five sealed wings")
    if len({r["history_sha256"] for r in rows.values()}) != len(NAMES):
        raise ValueError("expected five distinct histories")
    models = []
    for key, title in NAMES.items():
        row = rows[key]
        record = dict(data[key])
        digest = record.pop("display_sha256")
        m = dict(record["display"])
        e = row["peak"]
        chambers = set(row["chambers"])
        if (
            digest != _signature(record)
            or record["source_sha256"] != _inputs(row)
            or record["folder"] != row["folder"]
            or m["name"] != title
            or m["facts"] != _facts(row)
            or m["kind"] != "wing"
            or m["peakState"] != e
            or "flow" in m
            or m["timeUnit"] != "ms"
            or e["first_step"] != 1
            or e["last_step"] != row["steps"]
            or e["accepted_steps"] != row["steps"]
            or not 0 <= e["stress_gauss"] <= 7
            or not 1 <= e["stress_step"] <= row["steps"]
            or not {"front", "aft"} <= chambers
            or len(chambers) != (7 if key == "filled" else 2)
        ):
            raise ValueError(f"inconsistent sealed record for {key}")
        _check(m["times"], [1e3 * row["peak_stress_s"]], "peak time")
        _structure(m, row)
        m["series"] = _series(record, row, None if traces is None else traces[key])
        models.append(m)
    _check(rows["six"]["mass_kg"], rows["filled"]["mass_kg"], "trapped-air pair mass")
    for k in ("points", "cells", "originalCells", "cellMaterials", "sections"):
        if data["six"]["display"][k] != data["filled"]["display"][k]:
            raise ValueError("the trapped-air pair must have identical physical meshes")
    return models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="new self-contained HTML file")
    p.add_argument("--archive", type=Path, default=DEFAULT, help="compact display archive")
    p.add_argument("--audit", type=Path, default=AUDIT, help="five-run verification report")
    p.add_argument(
        "--pack", type=Path, help="pack a new archive from this directory of completed runs"
    )
    a = p.parse_args()
    if a.out.exists() or a.archive.resolve() == a.out.resolve():
        p.error("choose a new, separate HTML path")
    if a.pack and a.archive.exists():
        p.error("choose a new archive path for --pack")
    audit = json.loads(a.audit.read_text(encoding="utf-8"))
    rows = audit["runs"]
    if a.pack:
        records = pack(a.pack, rows)
        checked(records, rows, audit["traces"])
        a.archive.parent.mkdir(parents=True, exist_ok=True)
        with a.archive.open("x", encoding="utf-8") as f:
            json.dump(records, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    data = json.loads(a.archive.read_text(encoding="utf-8"))
    models = checked(data, rows, audit["traces"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_models(models, a.out)


if __name__ == "__main__":
    main()
