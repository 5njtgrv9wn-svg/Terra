"""Separate equal-clock and equal-grid comparisons on the same free 3-D wing."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from math import gcd
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools import beam_grid
from tools.beam_study import STARTS, _close

OPTIONS = {
    f"{s}{n}-{m}": (v, n, m)
    for s, v in (("u", "uniform"), ("b", "box"), ("z", "shift"))
    for n in beam_grid.BOX
    for m in beam_grid.BOX
    if n <= m
}
BASE = ("u16-16", "u16-24", "u24-24")
FIELDS = (
    "time_s",
    "inlet_m_s",
    "gust_m_s",
    "upstream_z_m_s",
    "tip_z_m",
    "twist_deg",
    "CL",
    "clamp_torsion_Nm",
)


def dt(c):
    return (c["chord_m"] / c["cells_per_chord"]) * c["lattice_speed"] / c["speed_m_s"]


def inputs(code, speed=90):
    """Grid n with clock m. Choose the slower lattice so dt matches in binary64."""
    if code not in OPTIONS:
        raise ValueError("unknown space and time pairing")
    variant, n, m = OPTIONS[code]
    key, pilot, base = beam_grid.inputs(n, speed, variant)
    if n == m:
        return key, pilot, base
    _, _, other = beam_grid.inputs(m, speed, "uniform")
    step = dt(other)
    lat = step * base["speed_m_s"] / (base["chord_m"] / n)
    for x in (lat, np.nextafter(lat, -np.inf), np.nextafter(lat, np.inf)):
        cfg = dict(
            base, lattice_speed=float(x), steps=other["steps"], ramp_steps=other["ramp_steps"]
        )
        if dt(cfg) == step and 0 < x <= base["lattice_speed"]:
            return (
                f"clock-beam-{speed}-{code}",
                dict(cfg, steps=pilot["steps"], snapshots=pilot["snapshots"]),
                cfg,
            )
    raise ValueError("no exact common clock")


def controls(codes, speed):
    if len(codes) < 2 or len(set(codes)) != len(codes):
        raise ValueError("specify at least two distinct controls")
    plans = {code: inputs(code, speed) for code in codes}
    for _, _, cfg in plans.values():
        if abs(dt(cfg) * cfg["steps"] - 1.5) > 1.0e-12:
            raise ValueError("use speeds giving a common end time")
    return plans


def generate(dest, codes, speed):
    plans = controls(codes, speed)
    dest.mkdir(parents=True, exist_ok=False)
    for key, short, long in plans.values():
        save_json(dest / ("pilot-" + key + ".json"), short)
        save_json(dest / (key + ".json"), long)


def synchronous(x, y, common):
    """Match physical sample instants, without aligning fitted phases or filtering.

    At different times per step the original discrete inlet ramp can differ.
    Keep its mismatch visible and compare the prescribed gust separately.
    """
    a, b = (len(z["time_s"]) for z in (x, y))
    n = gcd(a, b)
    if not n or (a == b) != common:
        raise ValueError("unexpected number of physical steps")
    histories = []
    for h, k in ((x, a), (y, b)):
        if any(len(h[f]) != k or not np.isfinite(h[f]).all() for f in FIELDS):
            raise ValueError("incomplete signals")
        stride = k // n
        row = {f: h[f][stride - 1 :: stride] for f in FIELDS}
        row["step"] = np.arange(1, n + 1)
        histories.append(row)
    first, second = histories
    for h in histories:
        _close(h["time_s"], h["step"] * (1.5 / n), "physical sample instants", atol=5e-13, rtol=0.0)
    if common:
        # Reject even round-off in matched times, inlet speed or gust.
        return dict(samples=n, matched=True, windows=beam_grid.differences(first, second))
    inlet = {f: np.max(abs(first[f] - second[f])) for f in ("inlet_m_s", "gust_m_s")}
    return dict(
        samples=n,
        matched=False,
        peak_inlet_difference=inlet,
        windows=beam_grid.difference_windows(first, second),
    )


def report(root, codes, speed):
    plans = controls(codes, speed)
    source = None
    rows, signals, drivers, pairs = {}, {}, {}, {}
    for code, plan in plans.items():
        key, r, h, s, d = beam_grid.measure(root, *plan)
        if source is None:
            source = s
        if s != source or (d and d != drivers.setdefault("refined_les.py", d)):
            raise ValueError("solver build changed")
        if r["dt_s"] != dt(plan[2]):
            raise ValueError("unexpected physical clock")
        if rows:
            _close(r["dry_Hz"], next(iter(rows.values()))["dry_Hz"], "dry frequencies")
        rows[code] = dict(r, name=key)
        signals[code] = {k: h[k] for k in FIELDS}
    for i, j in combinations(plans, 2):
        vi, ni, mi = OPTIONS[i]
        vj, nj, mj = OPTIONS[j]
        common = mi == mj
        if common or (vi, ni) == (vj, nj):
            pairs[i + " / " + j] = synchronous(signals[i], signals[j], common)
    if not pairs or any(not any(code in k.split(" / ") for k in pairs) for code in codes):
        raise ValueError("each control needs an equal-clock or equal-grid companion")
    return dict(
        source=source,
        drivers=drivers,
        starts_s=STARTS,
        runs=rows,
        comparisons=pairs,
        analysis_sha256={p.name: sha256(p) for p in (Path(__file__), Path(beam_grid.__file__))},
    )


def table(data):
    out = [
        "| Grid | Cells/chord | Lattice speed | Step (µs) | Hz | Twist (1/s) | Energy (1/s) | Covered sites | Direction |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for code, r in data["runs"].items():
        c = r["checks"]["checks"][-1]
        v = " | ".join(
            "—" if c[k] is None else f"{c[k]:.4f}"
            for k in ("twist_Hz", "twist_per_s", "energy_per_s")
        )
        cfg = r["case"]
        out.append(
            f"| {code} | {cfg['cells_per_chord']} | {cfg['lattice_speed']:.3f} | {r['dt_s'] * 1e6:.4f} | {v} | {r['summary']['total_covered_sites']} | {r['checks']['direction']} |"
        )
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    for name in ("generate", "runs", "study"):
        g.add_argument("--" + name, type=Path)
    p.add_argument("--controls", nargs="+", choices=OPTIONS, default=BASE)
    p.add_argument("--speed", type=int, default=90)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.runs:
        if not a.out or a.out.exists():
            p.error("select a new output path")
        d = report(a.runs, a.controls, a.speed)
        save_json(a.out, d)
    elif a.out:
        p.error("use --out with --runs")
    elif a.generate:
        generate(a.generate, a.controls, a.speed)
        return
    else:
        d = json.loads(a.study.read_text())
    print(table(d))


if __name__ == "__main__":
    main()
