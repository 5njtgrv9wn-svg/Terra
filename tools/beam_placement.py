"""Separate a weak prescribed gust from loads created by the lattice layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.beam_history import checked_history
from terra.beam_wing import BeamDynamics
from terra.output import save_json, sha256
from tools.beam_duration import prefix
from tools.beam_grid import BOX, match_build
from tools.beam_grid import inputs as grid_inputs
from tools.beam_replay import _record
from tools.refined_pair import grid_diagnostics

LAYOUTS = ("uniform", "reference", "centered", "displaced")
FIELDS = ("tip_z_m", "twist_deg", "CL", "clamp_torsion_Nm", "upstream_z_m_s")


def inputs(n, layout, pulse):
    """Hold the half-cell displacement to either sign and keep the original box."""
    if n not in BOX or layout not in LAYOUTS or type(pulse) is not bool:
        raise ValueError("choose an available placement and pulse")
    variant = "uniform" if layout == "uniform" else "box"
    _, _, base = grid_inputs(n, 90, variant)
    if layout in ("centered", "displaced"):
        a, b = BOX[n]
        offset = (3 * n - 1 - a[2] - b[2]) * 0.5
        assert abs(offset) == 0.5
        base.update(offset_dx=offset if layout == "centered" else -offset)
    if not pulse:
        base["gust_amplitude_m_s"] = 0.0
    cfg = dict(base, steps=base["steps"] // 6, snapshots=21)
    label = "gust" if pulse else "still"
    return (
        f"position-{n}-{layout}-{label}",
        dict(cfg, steps=128 if n == 16 else 80, snapshots=2),
        cfg,
    )


def generate(dest, levels, layouts):
    dest.mkdir(exist_ok=False, parents=True)
    for n in levels:
        for layout in layouts:
            for pulse in (False, True):
                name, pilot, cfg = inputs(n, layout, pulse)
                save_json(dest / (name + ".json"), cfg)
                save_json(dest / ("pilot-" + name + ".json"), pilot)


def _signals(h):
    return {
        k: dict(peak=np.max(abs(h[k])), rms=np.sqrt(np.mean(h[k] ** 2)), mean=np.mean(h[k]))
        for k in FIELDS
    }


def _pair(still, gust):
    """Descriptive difference of independent trajectories. No superposition assumption."""
    if not np.array_equal(still["time_s"], gust["time_s"]) or not np.array_equal(
        still["inlet_m_s"], gust["inlet_m_s"]
    ):
        raise ValueError("changed physical clock or ramp")
    if np.any(still["gust_m_s"]) or not np.any(gust["gust_m_s"]):
        raise ValueError("a zero-gust control and one gust are required")
    diff = {k: gust[k] - still[k] for k in FIELDS}
    a, b, d = _signals(still), _signals(gust), _signals(diff)
    return {
        k: dict(
            still=a[k],
            gust=b[k],
            difference=d[k],
            still_to_gust_rms=a[k]["rms"] / b[k]["rms"] if b[k]["rms"] else None,
            difference_to_gust_rms=d[k]["rms"] / b[k]["rms"] if b[k]["rms"] else None,
        )
        for k in FIELDS
    }


def _one(root, n, layout, pulse):
    key, pilot, cfg = inputs(n, layout, pulse)
    samples = cfg["steps"]
    # Standard unshifted releases already cover these exact commands. Audit
    # the complete source history before retaining its first quarter second.
    if pulse and layout in ("uniform", "reference") and not (root / key).exists():
        variant = "uniform" if layout == "uniform" else "box"
        key, pilot, old = grid_inputs(n, 90, variant)
        if old != dict(cfg, steps=old["steps"], snapshots=old["snapshots"]):
            raise ValueError("release command changed")
        cfg = old
    path = root / key
    early = prefix(root / ("pilot-" + key), path, (pilot, cfg))
    c, beam, count, damping, rec = _record(path)
    meta = json.loads((path / "metadata.json").read_text())
    s = json.loads((path / "summary.json").read_text())
    if meta["astra"] != json.loads(json.dumps(c.flow_options)):
        raise ValueError("fluid layout differs from placement input")
    astra, driver = match_build(meta, layout != "uniform")
    dyn = BeamDynamics(c, c.structural_geometry, beam, count, damping)
    h, checks, impulse, energy = checked_history(path, c, dyn, rec, s)
    if impulse or abs(h["time_s"][samples - 1] - 0.25) > 1e-12:
        raise ValueError("expected a quarter second of endpoint loads")
    grid = grid_diagnostics(h, s) if driver else None
    h = {k: v[:samples] for k, v in h.items()}
    energy = energy[:samples]
    center = -(meta["astra"]["origin"][2] / c.dx)
    offset = None if not driver else np.mean(np.asarray(c.fine_box)[:, 2]) - center
    j = np.unique(
        np.r_[
            np.linspace(0, samples - 1, 181, dtype=int),
            np.argmax(energy),
            np.argmax(abs(h["twist_deg"])),
        ]
    )
    return (
        dict(
            name=key,
            case=cfg,
            pilot=early,
            dt_s=c.dt,
            wing_index=center,
            box_offset_dx=offset,
            sha256={
                name: sha256(path / name)
                for name in (
                    "history.csv",
                    "coordinates.npz",
                    "fields.npz",
                    "summary.json",
                    "metadata.json",
                )
            },
            recording_checks=checks,
            recording_grid=grid,
            samples=samples,
            peak_ratio=max(h["ratio"]),
            covered=int(h["covered_sites"].sum()),
            uncovered=int(h["uncovered_sites"].sum()),
            trace={k: h[k][j] for k in ("time_s", "twist_deg", "tip_z_m", "CL")},
        ),
        h,
        astra,
        driver,
    )


def report(root, levels, layouts):
    pairs = {}
    common = module = None
    for n in levels:
        ref = None
        for layout in layouts:
            rows, histories = [], []
            for pulse in (False, True):
                rec, h, astra, driver = _one(root, n, layout, pulse)
                if common is None:
                    common = astra
                if module is None and driver:
                    module = driver
                if astra != common or (driver and module != driver):
                    raise ValueError("source mismatch")
                if pulse:
                    if ref is None:
                        ref = h["gust_m_s"].copy()
                    if not np.array_equal(ref, h["gust_m_s"]):
                        raise ValueError("gust changes across placements")
                rows.append(rec)
                histories.append(h)
            key = f"{n}-{layout}"
            if key in pairs:
                raise ValueError("repeated placement")
            pairs[key] = dict(still=rows[0], gust=rows[1], signals=_pair(*histories))
    return dict(
        pairs=pairs, source=common, refined_driver=module, analysis_sha256=sha256(Path(__file__))
    )


def table(study):
    lines = [
        "| Grid | Wing index | Box offset | No gust (µm) | With gust (µm) | Difference (µm) | No gust (mdeg) | With gust (mdeg) | Difference (mdeg) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, p in study["pairs"].items():
        a = p["still"]
        offset = "—" if a["box_offset_dx"] is None else f"{a['box_offset_dx']:+.1f}"
        numbers = [
            p["signals"][k][v]["rms"] * factor
            for k, factor in [("tip_z_m", 1e6), ("twist_deg", 1e3)]
            for v in ("still", "gust", "difference")
        ]
        entries = " | ".join(f"{x:.5g}" for x in numbers)
        lines.append(f"| {key} | {a['wing_index']:.1f} | {offset} | {entries} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    pair = p.add_mutually_exclusive_group(required=True)
    pair.add_argument("--generate", type=Path)
    pair.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--levels", type=int, nargs="+", choices=tuple(BOX), default=[16, 24])
    p.add_argument("--layouts", choices=LAYOUTS, nargs="+", default=LAYOUTS)
    a = p.parse_args()
    if a.generate:
        if a.out:
            p.error("use --out with --runs")
        return generate(a.generate, a.levels, a.layouts)
    if not a.out or a.out.exists():
        p.error("choose a new output path")
    d = report(a.runs, a.levels, a.layouts)
    print(table(d))
    save_json(a.out, d)


if __name__ == "__main__":
    main()
