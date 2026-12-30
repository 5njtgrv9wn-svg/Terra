"""Export every accepted step of selected channels in a compact CSV archive."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256

# Eight significant figures are enough for plotting but are unsuitable for
# differencing a residual or resuming an integration. Preserve double times.
SIGNALS = (
    "step",
    "time_s",
    "iterations",
    "ratio",
    "inlet_m_s",
    "gust_m_s",
    "upstream_z_m_s",
    "wake_z_m_s",
    "inlet_p_Pa",
    "upper_p_Pa",
    "downstream_p_Pa",
    "CL",
    "CD",
    "CM",
    "CL_exterior_estimate",
    "tip_z_m",
    "tip_pitch_deg",
    "lift_N",
    "twist_deg",
    "pitch_deg",
    "plunge_m",
    "elastic_twist_deg",
    "kinetic_J",
    "elastic_J",
    "damping_J",
    "work_J",
    "slip_rms_m_s",
    "links",
    "fallback_links",
    "uncovered_sites",
    "covered_sites",
    "wall_mass_error_kg",
    "wall_mass_correction_kg",
    "tip_x_m",
    "drag_N_m",
    "lift_N_m",
    "inside_p_Pa",
    "diametral_x_Pa",
    "diametral_y_Pa",
    "bore_energy_J",
    "bore_mass_defect_m3",
    "energy_defect_J",
    "center_x_m",
    "radial_m",
    "gas_work_J",
    "gas_drag_N",
    "gas_lift_N",
    "center_y_m",
    "CM_exterior_estimate",
    "power",
    "raw_power",
    "omega_rad_s",
    "incidence_deg",
    "torque_Nm",
    "time_chords",
    "root_bending_Nm",
    "fluid_step",
    "trailing_z_m",
    "CD_exterior_estimate",
    "work_quadrature_gap_J",
)


@contextmanager
def _fresh_output(dest):
    dest = Path(dest)
    with dest.open("xb") as target:
        try:
            yield target
        except BaseException:
            dest.unlink(missing_ok=True)
            raise


def trace(run, dest):
    run = Path(run)
    status = json.loads((run / "status.json").read_text())
    if status["status"] != "complete" or not status["samples"]:
        raise ValueError(f"no complete history for {run.name}")
    source = run / "history.csv"
    count = 0
    previous = -1
    last = None
    with (
        source.open(newline="") as src,
        _fresh_output(dest) as target,
        gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as zipped,
        io.TextIOWrapper(zipped, encoding="ascii", newline="") as stream,
    ):
        rows = csv.DictReader(src)
        keys = [k for k in SIGNALS if k in rows.fieldnames]
        if keys[:2] != ["step", "time_s"]:
            raise ValueError(f"{run.name} has no physical-time history")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(keys)
        for row in rows:
            step = int(row["step"])
            time = float(row["time_s"])
            if time <= previous or (last is not None and step != last + 1):
                raise ValueError("inconsistent time or step sequence")
            last, previous = step, time
            values = [float(row[key]) for key in keys[2:]]
            if not all(math.isfinite(v) for v in [time, *values]):
                raise ValueError("nonfinite output")
            writer.writerow([step, row["time_s"], *(format(v, ".8g") for v in values)])
            count += 1
        if count != status["samples"]:
            raise ValueError("unexpected number of accepted samples")
    return dict(samples=count, channels=keys, source_sha256=sha256(source), sha256=sha256(dest))


def load_trace(root, name):
    """Read one compressed history alongside its exact original input and metrics."""
    root = Path(root)
    if not name or name != Path(name).name:
        raise ValueError("select a trace by its single run label")
    path = root / "traces" / f"{name}.csv.gz"
    entry = json.loads((path.parent / "index.json").read_text())[path.name]
    result = json.loads((root / "results" / f"{name}.json").read_text())
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"archive checksum does not match {name}")
    if result["hashes"]["history.csv"] != entry["source_sha256"]:
        raise ValueError(f"history checksum does not match {name}")
    status = result["execution"]
    if status["status"] != "complete" or entry["samples"] != status["samples"]:
        raise ValueError(f"incomplete simulation {name}")
    with gzip.open(path, "rt") as stream:
        columns = stream.readline().strip().split(",")
        if columns != entry["channels"] or columns[:2] != ["step", "time_s"]:
            raise ValueError(f"inconsistent channels for {name}")
        data = np.loadtxt(stream, delimiter=",", ndmin=2)
    if (
        data.shape != (status["samples"], len(columns))
        or not np.all(np.isfinite(data))
        or np.any(data[:, 0] != np.trunc(data[:, 0]))
        or np.any(np.diff(data[:, 0]) != 1)
        or np.any(np.diff(data[:, 1]) <= 0)
    ):
        raise ValueError(f"inconsistent sample sequence for {name}")
    return result, {k: data[:, j] for j, k in enumerate(columns)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    if len({p.name for p in args.runs}) != len(args.runs):
        raise ValueError("use distinct run labels")
    args.out.mkdir(parents=True, exist_ok=False)
    index = {}
    for run in sorted(args.runs):
        path = args.out / (run.name + ".csv.gz")
        index[path.name] = trace(run, path)
        print(path.name, index[path.name]["samples"])
    save_json(args.out / "index.json", index)


if __name__ == "__main__":
    main()
