"""Compare a freely moving cantilever at fixed speed across wall grids and outer boxes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.beam_duration import prefix
from tools.beam_growth import decision
from tools.beam_study import STARTS, case, history, summarize
from tools.refined_pair import grid_diagnostics

BOX = {
    16: [[10, 4, 10], [68, 90, 36]],
    24: [[24, 12, 22], [84, 132, 50]],
    32: [[32, 16, 30], [112, 176, 66]],
}
VARIANTS = ("uniform", "box", "shift", "box-shift")


def inputs(level, speed, variant):
    if level not in BOX or variant not in VARIANTS:
        raise ValueError("unsupported level or grid control")
    cfg = case("sharp", speed, level, "small")
    key = f"grid-beam-{speed}-{level}-{variant}"
    if variant == "uniform":
        key = f"cantilever-sharp-{speed}-{level}-small"
    if "box" in variant:
        cfg["fine_box"] = [v.copy() for v in BOX[level]]
    if "shift" in variant:
        cfg["offset_dx"] = 0.5
    pilot = dict(cfg, steps=128 if level <= 16 else 80, snapshots=2)
    return key, pilot, cfg


def generate(dest, speeds, levels, variants):
    dest.mkdir(parents=True, exist_ok=False)
    for speed in speeds:
        for level in levels:
            for variant in variants:
                key, pilot, cfg = inputs(level, speed, variant)
                save_json(dest / ("pilot-" + key + ".json"), pilot)
                save_json(dest / (key + ".json"), cfg)


def match_build(meta, box):
    """Compare shared sources without omitting the optional grid module on local pairs."""
    astra = dict(meta["astra_sha256"])
    driver = astra.pop("refined_les.py", None)
    if bool(driver) != box or not meta["source_sha256"] or not astra:
        raise ValueError("inconsistent refinement provenance")
    return dict(astra=astra, structure=meta["source_sha256"]), driver


def differences(x, y):
    if not np.array_equal(x["step"], y["step"]) or not np.array_equal(x["time_s"], y["time_s"]):
        raise ValueError("different clocks for paired runs")
    for k in ("inlet_m_s", "gust_m_s"):
        if not np.array_equal(x[k], y[k]):
            raise ValueError("unmatched inlet")
    return difference_windows(x, y)


def difference_windows(x, y):
    """Measure paired signals after the caller checks both time and inlet histories."""
    out = []
    time = x["time_s"]
    for start, end in ((0, 0.25), (0.25, 0.8), (0.8, 1.5)):
        use = (time > start) & (time <= end + 1e-12)
        if not use.any():
            raise ValueError("missing physical window")
        fields = {}
        for k in ("upstream_z_m_s", "tip_z_m", "twist_deg", "CL", "clamp_torsion_Nm"):
            a, b = x[k][use], y[k][use]
            norm = np.linalg.norm(a)
            fields[k] = dict(
                original_rms=np.sqrt(np.mean(a * a)),
                other_rms=np.sqrt(np.mean(b * b)),
                relative_l2=np.linalg.norm(b - a) / norm if norm else None,
            )
        out.append(dict(start_s=start, end_s=end, fields=fields))
    return out


def one(root, speed, level, variant):
    return measure(root, *inputs(level, speed, variant))


def measure(root, key, pilot, cfg):
    """Apply identical prefix, physical and directional checks to a generated release."""
    folder = root / key
    prefix_check = prefix(root / ("pilot-" + key), folder, (pilot, cfg))
    r = summarize(folder)
    meta = json.loads((folder / "metadata.json").read_text())
    with_box = "fine_box" in cfg
    shared, driver = match_build(meta, with_box)
    h = history(folder / "history.csv", cfg["steps"])
    s = r["summary"]
    if meta["astra"].get("fine_box") != cfg.get("fine_box"):
        raise ValueError("box in fluid metadata differs from structural case")
    grid = grid_diagnostics(h, s) if with_box else None
    if not with_box and "grid_sync" in h:
        raise ValueError("uniform grid has unexpected transfer records")
    peak = r["diagnostics"]["rotation_check"]["peak_rad"]
    if not np.isclose(peak, s["max_rotation_rad"], rtol=1e-11, atol=0):
        raise ValueError("inconsistent angular excursion")
    checks = decision(r["windows"], peak)
    for w, c in zip(r["windows"], checks["checks"]):
        fit = w["fits"]["twist_deg"]
        c["twist_Hz"] = None if fit is None else fit["frequency_Hz"]
        tip = w["fits"]["tip_z_m"]
        c["tip_fit"] = tip
    return (
        key,
        dict(
            case=cfg,
            pilot=prefix_check,
            dt_s=r["dt_s"],
            dry_Hz=r["dry_Hz"],
            summary=s,
            grid=grid,
            checks=checks,
            sha256=r["sha256"],
            trace=r["trace"],
            consistency=r["consistency"],
        ),
        h,
        shared,
        driver,
    )


def report(root, speeds, levels, variants):
    """Compare independent trajectories at matched clocks before comparing fitted rates."""
    rows, drivers, pairs = {}, {}, {}
    source = None
    for u in speeds:
        for n in levels:
            baseline = None
            for v in variants:
                key, r, h, s, driver = one(root, u, n, v)
                if source is None:
                    source = s
                if s != source or (
                    driver and driver != drivers.setdefault("refined_les.py", driver)
                ):
                    raise ValueError("changed build")
                if key in rows:
                    raise ValueError("duplicate run")
                rows[key] = r
                if baseline is None:
                    first = key
                    baseline = h
                else:
                    pairs[key] = dict(base=first, windows=differences(baseline, h))
                del h
            del baseline
    if not rows:
        raise ValueError("empty study")
    return dict(
        source=source,
        drivers=drivers,
        starts_s=STARTS,
        runs=rows,
        comparisons=pairs,
        analysis_sha256=sha256(Path(__file__)),
    )


def table(d):
    out = [
        "| Grid | Cells/chord | Speed (m/s) | Twist (Hz) | Twist (1/s) | Tip (1/s) | Energy (1/s) | Sites covered | Combined |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in d["runs"].values():
        cfg = r["case"]
        name = "Box" if "fine_box" in cfg else "Uniform"
        if cfg.get("offset_dx"):
            name += " + ½"
        c = r["checks"]["checks"][-1]
        vals = [c[k] for k in ("twist_Hz", "twist_per_s", "tip_per_s", "energy_per_s")]
        entries = " | ".join("—" if x is None else f"{x:.3f}" for x in vals)
        out.append(
            f"| {name} | {cfg['cells_per_chord']} | {cfg['speed_m_s']:.3f} | {entries} | {r['summary']['total_covered_sites']} | {r['checks']['direction']} |"
        )
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    for arg in ("--generate", "--runs", "--study"):
        g.add_argument(arg, type=Path)
    p.add_argument("--speeds", type=int, nargs="+", default=[90])
    p.add_argument("--levels", type=int, nargs="+", default=[16, 24])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["uniform", "box"])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.runs:
        if not a.out or a.out.exists():
            p.error("use --out with a fresh path")
        d = report(a.runs, a.speeds, a.levels, a.variants)
        save_json(a.out, d)
    elif a.out:
        p.error("--out requires --runs")
    elif a.generate:
        generate(a.generate, a.speeds, a.levels, a.variants)
        return
    else:
        d = json.loads(a.study.read_text())
    print(table(d))


if __name__ == "__main__":
    main()
