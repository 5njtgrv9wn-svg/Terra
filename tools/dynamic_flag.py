"""Prepare FSI2 study inputs, export observables, verify fields or compare repeated runs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def _default():
    return json.loads((Path(__file__).resolve().parents[1] / "cases/flag-dynamic.json").read_text())


def label(configuration):
    c = dict(_default(), **configuration)
    n = c["cells_per_diameter"]
    u = round(1000 * c["lattice_speed"])
    x, z = c["elements"]
    m, q, i = c["modes"], c["enrich"], c["ib_iterations"]
    label = f"dyn-n{n}-u{u:03d}-e{x}x{z}-m{m}q{q}-i{i}"
    if not c["displaced_mass"]:
        label += "-raw-mass"
    if not c["correct_pressure"]:
        label += "-raw-pressure"
    return label


def cases(levels, sensitivities=False, speeds=(0.04, 0.02)):
    base = _default()
    for n in levels:
        if n <= 0 or n % 10:
            raise ValueError("use a positive multiple of ten per diameter")
        for speed in speeds:
            c = dict(base, cells_per_diameter=n, lattice_speed=speed)
            yield c
            if sensitivities:
                for change in (
                    dict(modes=12, enrich=5),
                    dict(elements=[168, 10]),
                    dict(ib_iterations=16),
                    dict(displaced_mass=False),
                    dict(correct_pressure=False),
                ):
                    yield dict(c, **change)


def summarize(paths):
    """One CSV row per observable. Retain the raw force and any missed checks."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "folder",
            "configuration",
            "duration_s",
            "settled",
            "passed",
            "observable",
            "midrange",
            "amplitude",
            "frequency_Hz",
            "midrange_error",
            "amplitude_relative_error",
            "frequency_relative_error",
            "status",
        ]
    )
    for folder in paths:
        config = json.loads((folder / "case.json").read_text())
        if config["kind"] != "flag-dynamic":
            raise ValueError(f"expected an FSI2 result at {folder}")
        row = json.loads((folder / "summary.json").read_text())
        fields = [folder, label(config), row["duration_s"], row["settled"], row["passed"]]
        if not row.get("metrics"):
            writer.writerow([*fields, *("" for _ in range(7)), row["status"]])
        for key, m in row.get("metrics", {}).items():
            errors = m["revised"]
            writer.writerow(
                [
                    *fields,
                    key,
                    m["midrange"],
                    m["amplitude"],
                    m["frequency_Hz"],
                    errors["midrange_error"],
                    errors["amplitude_relative_error"],
                    errors["frequency_relative_error"],
                    row["status"],
                ]
            )


def compare(paths):
    """Compare original accepted data, including the paired final restart."""
    from terra.output import sha256

    records = []
    for folder in paths:
        c, status, summary, meta = (
            json.loads((folder / f"{key}.json").read_text())
            for key in ("case", "status", "summary", "metadata")
        )
        if (
            c["kind"] != "flag-dynamic"
            or status["status"] != "complete"
            or status["samples"] != summary["steps"]
            or meta["initial_step"] != 0
        ):
            raise ValueError("comparison requires completed FSI2 runs from rest")
        step = summary["steps"]
        names = ["case.json", "history.csv", "trace.npz", "fields.npz", "summary.json"]
        if c.get("checkpoint_s", 2):
            names += [
                "restart/index.json",
                f"restart/{step:09d}-fluid.npz",
                f"restart/{step:09d}-solid.npz",
            ]
        records.append(
            dict(
                run=folder.name,
                steps=step,
                astra_sha256=meta["astra_sha256"],
                sha256={name: sha256(folder / name) for name in names},
            )
        )
    a, b = (rec["sha256"] for rec in records)
    same = {key: a.get(key) == b.get(key) for key in sorted(a.keys() | b.keys())}
    return dict(identical=all(same.values()), matching_files=same, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="new directory for input files")
    action.add_argument("--summarize", type=Path, nargs="+", help="existing output directories")
    action.add_argument("--check", type=Path, nargs="+", help="verify existing snapshots")
    action.add_argument("--compare", type=Path, nargs=2, help="compare two runs by file digest")
    parser.add_argument("--levels", type=int, nargs="+", default=[10, 20])
    parser.add_argument(
        "--speeds", type=float, choices=[0.04, 0.02, 0.01], nargs="+", default=[0.04, 0.02]
    )
    parser.add_argument("--sensitivities", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    if args.compare:
        result = compare(args.compare)
        print(json.dumps(result, indent=2))
        if not result["identical"]:
            raise SystemExit(1)
        return
    if args.check:
        from terra.flag_diagnostics import check_frames

        print(json.dumps({str(path): check_frames(path) for path in args.check}, indent=2))
        return
    args.out.mkdir(exist_ok=False, parents=True)
    for case in cases(args.levels, args.sensitivities, args.speeds):
        (args.out / (label(case) + ".json")).write_text(json.dumps(case, indent=2) + "\n")


if __name__ == "__main__":
    main()
