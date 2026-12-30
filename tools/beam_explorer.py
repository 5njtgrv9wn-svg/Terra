"""Write a self-contained comparison of accepted free-wing histories and full-rate fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import sha256
from tools.beam_growth import compare
from tools.beam_study import STARTS, _close

HERE = Path(__file__).resolve()
ARCHIVE = HERE.parents[1] / "docs" / "studies" / "beam-wing.json"
CHANNELS = (
    "twist_deg",
    "tip_z_m",
    "tip_axis_z_m",
    "clamp_torsion_Nm",
    "clamp_flexure_Nm",
    "CL",
    "mechanical_J",
    "max_rotation_rad",
)
PEAKS = {
    "peak_tip_m": "tip_z_m",
    "peak_twist_deg": "twist_deg",
    "max_rotation_rad": "max_rotation_rad",
    "peak_clamp_flexure_Nm": "clamp_flexure_Nm",
    "peak_clamp_torsion_Nm": "clamp_torsion_Nm",
}


def checked_trace(run):
    """All peaks for the plotted metrics were retained in the display sample."""
    tr = run["trace"]
    x = np.asarray(tr["time_s"], float)
    if x.ndim != 1 or len(x) < 601 or not np.isfinite(x).all() or np.min(np.diff(x)) <= 0:
        raise ValueError("need a complete display clock")
    step = run["dt_s"]
    c = run["case"]
    if not step > 0:
        raise ValueError("invalid step")
    _close(
        step, c["lattice_speed"] * c["chord_m"] / c["cells_per_chord"] / c["speed_m_s"], "time step"
    )
    # Every retained endpoint must lie on the accepted clock.
    k = x / step
    _close(k, np.rint(k), "display clock", rtol=0, atol=5e-8)
    _close(k[[0, -1]], np.array([1, c["steps"]]), "time extent")
    if abs(x[-1] - 1.5) > 0.501 * step:
        raise ValueError("expected a 1.5-second release")
    result = {"time_s": x.tolist()}
    for key in CHANNELS:
        a = np.asarray(tr[key], float)
        if a.shape != x.shape or not np.isfinite(a).all():
            raise ValueError("incomplete " + key)
        if key in ("mechanical_J", "max_rotation_rad") and np.min(a) < 0:
            raise ValueError("invalid " + key)
        result[key] = a.tolist()
    for key, metric in PEAKS.items():
        _close(max(abs(np.asarray(result[metric]))), run["summary"][key], key)
    return result


def subset(run, analysis):
    trace = checked_trace(run)
    windows = []
    if len(run["windows"]) != len(STARTS) or len(analysis["checks"]) != len(STARTS):
        raise ValueError("missing analysis window")
    for w, c, start in zip(run["windows"], analysis["checks"], STARTS):
        _close(c["start_s"], start, "analysis start")
        _close(w["end_s"], trace["time_s"][-1], "window end")

        def residual(key, window=w):
            fit = window["fits"][key]
            return None if fit is None else fit["relative_fit_error"]

        fit = w["fits"]["twist_deg"]
        if fit:
            _close(fit["growth_per_s"], c["twist_per_s"], "twist rate")
        joint = [v["growth_per_s"] for v in c["joint"]]
        windows.append(
            dict(
                start=start,
                frequency=fit and fit["frequency_Hz"],
                twist=c["twist_per_s"],
                crests=c["crest_per_s"],
                tip=c["tip_per_s"],
                twistError=residual("twist_deg"),
                tipError=residual("tip_z_m"),
                joint=float(np.median(joint)) if joint else None,
                energy=c["energy_per_s"],
                work=c["net_J"],
                samples=w["samples"],
            )
        )
    s = run["summary"]
    return dict(
        wall=analysis["wall"],
        level=analysis["level"],
        speed=analysis["speed_m_s"],
        direction=analysis["direction"],
        twistDirection=analysis["twist"]["direction"],
        issues=list(
            dict.fromkeys(
                analysis["issues"]
                + [k.replace("pitch", "twist") for k in analysis["twist"]["issues"]]
            )
        ),
        steps=run["case"]["steps"],
        peak=s["peak_twist_deg"],
        angle=s["max_rotation_rad"],
        ratio=s["max_ratio"],
        covers=s.get("total_covered_sites"),
        released=s.get("total_uncovered_sites"),
        trace=trace,
        windows=windows,
    )


def payload(study):
    """Apply the registered screen at original precision before serialising the plots."""
    raw = json.loads(study.read_text(encoding="utf-8"))
    analysis = compare(raw)
    data = []
    keys = set()
    errors = 0
    for name, a in analysis["runs"].items():
        if a["status"] != "complete":
            errors += 1
            continue
        key = a["speed_m_s"], a["wall"], a["level"]
        if key in keys:
            raise ValueError("duplicate completed release")
        keys.add(key)
        data.append(subset(raw["runs"][name], a))
    if len(data) < 2:
        raise ValueError("expected two or more complete small-pulse releases")
    data.sort(key=lambda r: (r["speed"], r["wall"], r["level"]))
    return dict(runs=data, failed=errors, sha=sha256(study))


def write(study, out):
    if out.suffix.lower() != ".html" or out.exists():
        raise ValueError("use a new HTML file")
    data = payload(study)
    source = HERE.with_suffix(".html").read_text(encoding="utf-8")
    if source.count("__TERRA_DATA__") != 1:
        raise ValueError("invalid template")
    obj = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(source.replace("__TERRA_DATA__", obj))
    print(f"{len(data['runs'])} complete releases, {data['failed']} omitted after failure. {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=ARCHIVE)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    try:
        write(a.study, a.out)
    except (KeyError, ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
