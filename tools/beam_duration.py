"""Track a weak 3-D cantilever response over two additional 1.5 second intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.beam_cycle_energy import phase_checks
from tools.beam_growth import decision
from tools.beam_replay import _record
from tools.beam_study import STARTS, case, history, summarize, window

WIDTH = 1.5
BLOCKS = 3


def inputs(percent, level=16):
    """Change only the number of steps. Use the same sparse frame budget."""
    c = case("sharp", percent, level, "small")
    dt = c["lattice_speed"] * (c["chord_m"] / level) / c["speed_m_s"]
    if not np.isclose(c["steps"] * dt, WIDTH, rtol=0, atol=1e-12):
        raise ValueError("release clock must land on the block boundary")
    return c, dict(c, steps=BLOCKS * c["steps"])


def stem(percent, level):
    return f"cantilever-sharp-{percent}-{level}-small"


def generate(dest, speeds, level):
    if not speeds or len(set(speeds)) != len(speeds):
        raise ValueError("expected distinct speeds")
    rows = {stem(v, level): inputs(v, level)[1] for v in speeds}
    dest.mkdir(parents=True, exist_ok=False)
    for k, v in rows.items():
        save_json(dest / (k + "-long.json"), v)


def prefix(original, extended, settings):
    """Snapshots are for display. Compare all step data, loads and structural states."""
    short, long = settings
    for p, c in zip((original, extended), (short, long)):
        status = json.loads((p / "status.json").read_text())
        if (
            status["status"] != "complete"
            or status["samples"] != c["steps"]
            or json.loads((p / "case.json").read_text()) != c
        ):
            raise ValueError("expected complete, matched releases")
    a, b = (json.loads((p / "metadata.json").read_text()) for p in (original, extended))
    for key in ("astra", "source_sha256", "astra_sha256"):
        if not a[key] or a[key] != b[key]:
            raise ValueError(f"changed {key}")
    files = ("history.csv", "coordinates.npz")
    with (original / files[0]).open("rb") as f, (extended / files[0]).open("rb") as g:
        n = 0
        for block in iter(lambda: f.read(2**18), b""):
            if g.read(len(block)) != block:
                raise ValueError("different history prefix")
            n += block.count(b"\n")
        if n != short["steps"] + 1:
            raise ValueError("missing history rows")
    n = short["steps"] + 1
    with (
        np.load(original / files[1], allow_pickle=False) as x,
        np.load(extended / files[1], allow_pickle=False) as y,
    ):
        for key in ("t", "q", "qv", "qa", "Q"):
            if len(x[key]) != n or not np.array_equal(x[key], y[key][:n]):
                raise ValueError(f"different {key} prefix")
        for key in ("dry_M", "M_displaced", "K", "C"):
            if not np.array_equal(x[key], y[key]):
                raise ValueError(f"different matrix {key}")
    return dict(
        steps=n - 1,
        sha256={
            k: sha256(original / k) for k in files + ("metadata.json", "case.json", "status.json")
        },
    )


def checks(h, rec, peak, index):
    offset = WIDTH * index
    rows = [window(h, rec, offset + t, False, end=offset + WIDTH) for t in STARTS]
    data = decision(rows, peak, offset_s=offset)
    for row, w in zip(data["checks"], rows):
        row.update(
            end_s=w["end_s"],
            samples=w["samples"],
            twist_Hz=w["fits"]["twist_deg"] and w["fits"]["twist_deg"]["frequency_Hz"],
            twist_relative_error=w["fits"]["twist_deg"]
            and w["fits"]["twist_deg"]["relative_fit_error"],
            tip_relative_error=w["fits"]["tip_z_m"] and w["fits"]["tip_z_m"]["relative_fit_error"],
            energy_balance=w["work"]["exterior_estimate"]["relative_balance_error"],
        )
        row["same_phase"] = phase_checks(h, rec, w["start_s"], w["end_s"], row["twist_Hz"])
    return data


def one(original, extended, settings):
    shared = prefix(original, extended, settings)
    data = summarize(extended, duration=BLOCKS * WIDTH)
    c, _, _, _, rec = _record(extended)
    h = history(extended / "history.csv", c.steps)
    peak = h["max_rotation_rad"].max()
    rows = []
    for i in range(BLOCKS):
        span = slice(i * c.steps // BLOCKS, (i + 1) * c.steps // BLOCKS)
        stats = checks(h, rec, peak, i)
        stats.update(
            start_s=i * WIDTH,
            end_s=(i + 1) * WIDTH,
            peak_rad=h["max_rotation_rad"][span].max(),
            twist_rms_deg=h["twist_deg"][span].std(),
            tip_rms_m=h["tip_z_m"][span].std(),
        )
        rows.append(stats)
    for k in ("case", "dt_s", "dry_Hz", "summary", "consistency", "diagnostics", "sha256"):
        if k not in data:
            raise ValueError("missing structural audit " + k)
    keep = {
        k: data[k]
        for k in ("case", "dt_s", "dry_Hz", "summary", "consistency", "diagnostics", "sha256")
    }
    return dict(**keep, prefix=shared, blocks=rows)


def analyze(root, speeds, level):
    if not speeds or len(set(speeds)) != len(speeds):
        raise ValueError("expected distinct speeds")
    results = {}
    common = {}
    for speed in sorted(speeds):
        name = stem(speed, level)
        p = root / name
        a = json.loads((p / "metadata.json").read_text())
        for key in ("source_sha256", "astra_sha256"):
            if a[key] != common.setdefault(key, a[key]):
                raise ValueError("use a single solver build")
        results[name] = one(p, root / (name + "-long"), inputs(speed, level))
    src = Path(__file__).resolve().parent
    return dict(
        runs=results,
        common=common,
        analysis_sha256={
            k: sha256(src / k)
            for k in (
                "beam_duration.py",
                "beam_study.py",
                "beam_growth.py",
                "beam_replay.py",
                "beam_cycle_energy.py",
            )
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--generate", type=Path)
    action.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--speeds", nargs="+", type=int, default=[91, 92])
    p.add_argument("--level", type=int, default=16)
    a = p.parse_args()
    if a.generate and not a.out:
        generate(a.generate, a.speeds, a.level)
    elif a.runs and a.out and not a.out.exists():
        save_json(a.out, analyze(a.runs, a.speeds, a.level))
    else:
        p.error("use --generate alone, or provide a new path with --runs and --out")


if __name__ == "__main__":
    main()
