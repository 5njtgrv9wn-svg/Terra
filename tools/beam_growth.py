"""Compare post-pulse directions on the same wing without fitting a critical speed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.beam_sweep import LOAD_CHANNELS as LOAD_CHANNELS
from terra.beam_sweep import classify
from terra.output import save_json, sha256
from tools.beam_study import STARTS, WALLS, _close, case


def decision(windows, peak_angle, *, offset_s=0.0):
    """Use the general cantilever check on the three preselected release windows."""
    if not np.isfinite(offset_s) or offset_s < 0:
        raise ValueError("invalid window offset")
    return classify(windows, peak_angle, tuple(offset_s + x for x in STARTS), offset_s + 1.5)


def brackets(runs):
    """Adjacent changes only. Retain speed order and inconclusive cases."""
    groups = {}
    for name, r in runs.items():
        groups.setdefault((r["wall"], r["level"]), []).append((r["speed_m_s"], name))
    found = []
    for group in groups.values():
        group.sort()
        for (lo, a), (hi, b) in zip(group, group[1:]):
            if lo == hi:
                raise ValueError("repeated speed, grid and wall")
            x, y = runs[a]["direction"], runs[b]["direction"]
            if {x, y} == {"growth", "decay"}:
                found.append(
                    dict(first=a, second=b, from_state=x, to_state=y, interval_m_s=[lo, hi])
                )
    return found


def compare(study):
    _close(study["starts_s"], STARTS, "analysis windows")
    runs = {}
    for name, r in study["runs"].items():
        cfg = r["case"]
        if cfg.get("gust_amplitude_m_s") != 0.0002:
            continue
        wall = "sharp" if cfg.get("wall") == "sharp" else cfg.get("marker_kernel", "roma")
        level = cfg["cells_per_chord"]
        u = cfg["speed_m_s"]
        speed = round(100 * u / case("roma")["speed_m_s"])
        if cfg != case(wall, speed, level, "small") or wall not in WALLS:
            raise ValueError("expected centred matched small pulses")
        record = dict(wall=wall, level=level, speed_m_s=u, status=r["status"])
        if r["status"] == "complete":
            rot = r["diagnostics"]["rotation_check"]
            _close(rot["peak_rad"], r["summary"]["max_rotation_rad"], "peak angle")
            record.update(decision(r["windows"], rot["peak_rad"]))
        else:
            record["direction"] = "uncertain"
        runs[name] = record
    if not runs:
        raise ValueError("need small-pulse records")
    return dict(runs=runs, adjacent_changes=brackets(runs))


def table(report):
    def fmt(x):
        return "—" if x is None else f"{x:+.3f}"

    lines = [
        "| Wall | Cells/chord | Speed (m/s) | Twist | Crests | Joint | Tip | Work | Twist check | Combined |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in sorted(
        report["runs"].values(), key=lambda r: (r["level"], WALLS.index(r["wall"]), r["speed_m_s"])
    ):
        head = f"| {r['wall']} | {r['level']} | {r['speed_m_s']:.3f} |"
        if r["status"] != "complete":
            lines.append(head + " — | — | — | — | — | failed | uncertain |")
            continue
        w = r["checks"][-1]
        g = [p["growth_per_s"] for p in w["joint"]]
        cells = [
            w["twist_per_s"],
            w["crest_per_s"],
            np.median(g) if g else None,
            w["tip_per_s"],
            w["energy_per_s"],
        ]
        lines.append(
            head
            + " "
            + " | ".join(map(fmt, cells))
            + f" | {r['twist']['direction']} | {r['direction']} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = compare(json.loads(args.study.read_text()))
    if args.out:
        if args.out.exists():
            raise FileExistsError(args.out)
        save_json(
            args.out,
            dict(data, study_sha256=sha256(args.study), analysis_sha256=sha256(Path(__file__))),
        )
    print(table(data))


if __name__ == "__main__":
    main()
