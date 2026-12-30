"""Audit a sharp-wing pair differing only in the time assigned to the streamed impulse."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.sweep import _signature, sample
from tools.free_wing import AFTER, load_columns, mechanics
from tools.replay_events import read
from tools.sharp_mount import record, resolve
from tools.wing_matrix import matrix


def exchange(t, step, work, stream, gap, convention):
    """Check signed work on the entire accepted time grid, before any fit window."""
    if (
        not np.allclose(t, step * np.arange(1, len(t) + 1), rtol=1e-11, atol=1e-15)
        or not np.isfinite([work, stream, gap]).all()
    ):
        raise ValueError("inconsistent clock or nonfinite interface history")
    defect = work - stream - step * gap
    scale = float(np.sum(abs(work)))
    if not scale > 0:
        raise ValueError("no wall work")
    if convention == "impulse" and np.sum(abs(defect)) > 1e-20 + 1e-8 * scale:
        raise ValueError("inconsistent exchange of wall impulse")
    return dict(
        net_J=work.sum(),
        total_absolute_J=scale,
        stream_J=stream.sum(),
        total_absolute_velocity_correction_J=np.sum(abs(gap)) * step,
        total_absolute_quadrature_gap_J=np.sum(abs(defect)),
        net_quadrature_gap_J=defect.sum(),
        relative_absolute_quadrature_gap=np.sum(abs(defect)) / scale,
    )


def read_work(path, dt, convention):
    if convention not in ("impulse", "endpoint"):
        raise ValueError("unknown timing")
    with (path / "history.csv").open() as f:
        keys = f.readline().strip().split(",")
        cols = [keys.index(k) for k in ("time_s", "work_J", "ib_body_J", "coupling_power_gap_W")]
        t, w, b, g = np.loadtxt(f, delimiter=",", usecols=cols, ndmin=2).T
    return exchange(t, dt, w, b, g, convention)


def cases(levels, speeds, threads=1, half=False):
    cfg = matrix(levels, speeds, threads, boundary="radiation", collision="recursive", wall="sharp")
    for n in levels:
        for u in speeds:
            for option in ["", "-half-dt"] if half else [""]:
                label = f"{u:g}m-s-{n}cells{option}"
                pair = {}
                for choice in ["endpoint", "impulse"]:
                    name = f"sharp-rec-rad-spring-{u:g}-{choice}{option}-{n}"
                    pair[choice] = (name, cfg[name])
                yield label, pair


def match_wall(common, other):
    """Check common physical and numerical inputs, including solver digests."""

    def reduced(signature, wall, correction):
        d = dict(signature)
        if d.pop("wall") != wall or d.pop("displaced_mass") is not correction:
            raise ValueError("unexpected wall or displaced-fluid correction")
        if not d.get("source_sha256") or not d.get("astra_sha256"):
            raise ValueError("missing build identification")
        return d

    if reduced(common, "sharp", False) != reduced(other, "diffuse", True):
        raise ValueError("wall controls differ in build, fixture or physical inputs")


def marker(root, cfg, common, reference):
    """Recompute rates for a no-slip marker replay on the identical solver build."""
    n, u = cfg["cells_per_chord"], cfg["speed_m_s"]
    name = f"paired-rec-rad-spring-{u:g}-{n}"
    path = root / name
    expected = {k: v for k, v in cfg.items() if k not in {"wall", "outer_time_scheme"}}
    expected["displaced_mass"] = True
    if read(path, "case") != expected:
        raise ValueError("incorrect marker replay inputs")
    state, meta = read(path, "status"), read(path, "metadata")
    if state["status"] != "complete" or state["samples"] != cfg["steps"]:
        raise ValueError("marker replay incomplete")
    c, signature = _signature(path)
    signature.update(source_sha256=meta["source_sha256"])
    if signature.pop("outer_time_scheme") != "endpoint":
        raise ValueError("expected endpoint marker forcing")
    match_wall(common, signature)
    for field, k in [("total_dry_mass_kg", "dry_mass_kg"), ("structural_mass_kg", "solid_mass_kg")]:
        if not np.isclose(meta[field], reference[k], rtol=1e-11, atol=1e-16):
            raise ValueError("physical masses differ")
    if not 0 < meta["effective_mass_kg"] < meta["structural_mass_kg"]:
        raise ValueError("missing displaced-fluid mass correction")
    fit = sample(path, c, AFTER)
    summary = read(path, "summary")
    if fit["peak_coupling_ratio"] > 1 or summary["max_ratio"] > 1:
        raise ValueError("unconverged marker coupling")
    return dict(
        run=name,
        case=expected,
        fit=fit,
        hashes={
            k: sha256(path / k)
            for k in ("case.json", "metadata.json", "history.csv", "status.json", "summary.json")
        },
        effective_mass_kg=meta["effective_mass_kg"],
        physical_mass_kg=meta["structural_mass_kg"],
        total_dry_mass_kg=meta["total_dry_mass_kg"],
        peak_density_departure=summary["peak_density_departure"],
        peak_lattice_mach=summary["max_lattice_mach"],
        **mechanics(load_columns(path / "history.csv"), c, AFTER),
    )


def audit(root, levels, speeds, threads=1, half=False, paired=False):
    report = dict(pairs={}, runs={}, failures={})
    for label, pair in cases(levels, speeds, threads, half):
        data, comparison = {}, None
        if label in report["pairs"]:
            raise ValueError("duplicate comparison")
        for choice, (name, cfg) in pair.items():
            path, event, failure = resolve(root, name, cfg)
            if failure:
                report["failures"][name] = failure
            if path is None:
                continue
            signature, row = record(path, "original", None, event)
            if signature.pop("outer_time_scheme") != choice:
                raise ValueError("unexpected time convention")
            if comparison is not None and signature != comparison:
                raise ValueError("unmatched wall timing controls")
            comparison = signature
            row["case"] = cfg
            row["exchange"] = read_work(path, row["fit"]["dt_s"], choice)
            row["time_scheme"] = choice
            report["runs"][name] = row
            data[choice] = name
        group = dict(runs=data, common=comparison, complete=len(data) == 2)
        if len(data) == 2:
            e, i = (report["runs"][data[k]] for k in ["endpoint", "impulse"])
            group["delta_energy_rate_per_s"] = (
                i["budget"]["energy_rate_per_s"] - e["budget"]["energy_rate_per_s"]
            )
            group["delta_peak_pitch_deg"] = (
                i["fit"]["peak_abs_pitch_deg"] - e["fit"]["peak_abs_pitch_deg"]
            )

            def rate(row):
                p = row["fit"]["windows"]["full"]["pitch"]
                return p and p["growth_per_s"]

            if rate(i) is not None and rate(e) is not None:
                group["delta_pitch_rate_per_s"] = rate(i) - rate(e)
        if paired and "half-dt" not in label and "endpoint" in data:
            endpoint = report["runs"][data["endpoint"]]
            check = marker(root, endpoint["case"], comparison, endpoint)
            group["marker"] = check
        report["pairs"][label] = group
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--levels", type=int, nargs="+", default=[16, 24])
    p.add_argument("--speeds", type=float, nargs="+", default=[6, 9])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--half", action="store_true", help="also check half-step pairs")
    p.add_argument(
        "--paired", action="store_true", help="compare the same-build marker runs at the base step"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("supply a new output path")
    save_json(
        args.out, audit(args.runs, args.levels, args.speeds, args.threads, args.half, args.paired)
    )


if __name__ == "__main__":
    main()
