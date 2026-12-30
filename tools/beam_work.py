"""Replay one measured-wing trajectory with matched clocks and a range of vortex lattices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.beam_wing import BeamDynamics
from terra.output import save_json, sha256
from tools.beam_replay import _record, replay
from tools.beam_study import _close, _test_specimen, frames, history

# Times align with both the 16/c and 24/c native steps and all four
# panel clocks at 91 chords/s. Allow a fraction of a step for ceil/floor.
WINDOWS = {
    "early": (0.4199999, 0.84860),
    "overlap": (0.56249, 0.84275),
    "long": (0.56249, 1.35372),
}
PANELS = {
    "12x24": {},
    "18x36": dict(m=18, n=36),
    "24x48": dict(m=24, n=48),
    "30x60": dict(m=30, n=60),
}
CONTROLS = {
    "wake": dict(wake_chords=30),
    "mirror": dict(mirror=True),
    "filter": dict(cutoff_hz=60.0),
}
LOADS = ("exterior_estimate", "uvlm")


def _curves(d, fields, record):
    """Integrate separate work terms from the replay fields on the common grid."""
    time, q = fields["t"], fields["q"]
    t = record["common"]
    theta = q @ d.theta[-1]
    z = -q @ d.h[-1] - (0.25 * d.beam.chord - d.beam.axis) * theta
    series = dict(time_s=time, tip_z_m=z, twist_deg=np.degrees(theta))
    for name in LOADS:
        f = fields["Q_" + name]
        w = 0.5 * (f[1:] + f[:-1]) * np.diff(q, axis=0)
        if not np.isfinite(w).all():
            raise ValueError("nonfinite replay")
        total = np.vstack((np.zeros(w.shape[1]), np.cumsum(w, axis=0)))
        for key, index in (
            ("bending", slice(None, d.count)),
            ("torsion", slice(d.count, None)),
            ("total", slice(None)),
        ):
            y = total[:, index].sum(axis=1)
            _close(y[-1], t[name][key + "_J"], "replay work", atol=1e-14)
            series[name + "_" + key + "_J"] = y
    return series


def _at_common_time(records):
    """A panel change must not change the accepted integration endpoints."""
    ref = records["12x24"]
    for record in records.values():
        if record["input_sha256"] != ref["input_sha256"]:
            raise ValueError("mixed trajectories")
        for k in ("start_s", "end_s"):
            _close(record["common"][k], ref["common"][k], "matched endpoints", rtol=0)
            _close(record["native"][k], ref["common"][k], "native endpoints", rtol=0)
        _close(record["trim"]["native_end_offset_s"], 0.0, "native end offset")
        for load in LOADS:
            v = record["common"][load]
            _close(v["bending_J"] + v["torsion_J"], v["total_J"], "partition of work")
        if record["sampled_panel_projection_max_error_Nm"] > 1e-9:
            raise ValueError("inconsistent panel forces")


def collect(folder, long=False):
    c, b, n, damping, r = _record(folder)
    _test_specimen(c)
    if (
        c.cells_per_chord not in (16, 24, 32)
        or not np.isclose(c.speed_m_s, 27.7368, rtol=1e-12, atol=0)
        or c.lattice_speed != 0.06
    ):
        raise ValueError(
            "matched clocks require the reference speed and 16, 24 or 32 sites per chord"
        )
    d = BeamDynamics(c, c.structural_geometry, b, n, damping)
    h = history(folder / "history.csv", c.steps)
    audit = frames(folder, d, r, h, c.dt)
    configurations = (
        {"long": {**PANELS, **CONTROLS}}
        if long
        else {"early": PANELS, "overlap": {"12x24": {}, "18x36": PANELS["18x36"], **CONTROLS}}
    )
    intervals = {}
    for label, changes in configurations.items():
        start, end = WINDOWS[label]
        results = {}
        curves = None
        for name, knobs in changes.items():
            record, fields = replay(folder, start_s=start, end_s=end, **knobs)
            results[name] = record
            if name == "12x24":
                curves = _curves(d, fields, record)
        _at_common_time(results)
        t = curves["time_s"]
        inside = (h["time_s"] >= t[0] - 1e-10) & (h["time_s"] <= t[-1] + 1e-10)
        intervals[label] = dict(
            records=results,
            curves=curves,
            max_rotation_rad=max(h["max_rotation_rad"][inside]),
            samples=int(inside.sum()),
        )
    return dict(
        run=folder.name,
        inputs=json.loads((folder / "case.json").read_text()),
        audit=audit,
        intervals=intervals,
        study_sha256=sha256(Path(__file__)),
        history_sha256=sha256(folder / "history.csv"),
        fields_sha256=sha256(folder / "fields.npz"),
    )


def render(study, path):
    """The two models do work on exactly the same accepted generalized path."""
    from tools.figures import DARK, RED, TEAL, _heading, _save, plt, style

    style()
    name = "long" if "long" in study["intervals"] else "early"
    panel = study["intervals"][name]
    _at_common_time(panel["records"])
    ref = panel["records"]["12x24"]["common"]
    z = panel["curves"]
    t = np.asarray(z["time_s"])
    checks = panel["records"]
    cfg = study["inputs"]
    factor, unit = (
        (1e3, "mJ") if max(abs(ref[k]["total_J"]) for k in LOADS) > 0.001 else (1e6, "µJ")
    )
    legend = ("ASTRA exterior estimate", "Vortex lattice")
    colors = (TEAL, RED)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(top=0.81, bottom=0.151, left=0.08, right=0.97, hspace=0.56, wspace=0.26)
    _heading(
        fig,
        "Work on the same bending and twisting wing",
        f"{cfg['speed_m_s']:g} m/s   ·   {cfg['cells_per_chord']} fluid cells per chord   ·   {cfg['gust_amplitude_m_s']:g} m/s inlet pulse   ·   "
        f"{t[0]:.4f}–{t[-1]:.4f} s   ·   maximum rotation {np.degrees(panel['max_rotation_rad']):.2f}°",
    )
    a, b, c, d = ax.flat
    a.set_title("Recorded motion on the replay grid", loc="left")
    a.plot(t, z["twist_deg"], color=DARK)
    a.set(xlabel="Time (s)", ylabel="Tip twist (°)", xlim=(t[0], t[-1]))
    b.set_title("Cumulative work from each flow model", loc="left")
    b.set(xlabel="Time (s)", ylabel=f"Work ({unit})", xlim=(t[0], t[-1]))
    c.set_title("How bending and torsion contribute", loc="left")
    c.set_ylabel(f"Work in the full interval ({unit})")
    channels = ("bending", "torsion", "total")
    c.set_xticks([0, 1, 2], ["Bending", "Torsion", "Net"])
    for i, (model, color) in enumerate(zip(LOADS, colors)):
        series = factor * np.asarray(z[model + "_total_J"])
        _close(series[-1], factor * ref[model]["total_J"], "plotted work", atol=1e-11)
        b.plot(t, series, color=color, label=legend[i])
        c.bar(
            np.arange(3) + (i - 0.5) * 0.34,
            [factor * ref[model][k + "_J"] for k in channels],
            width=0.32,
            color=color,
        )
    b.legend(loc="best", fontsize=9)
    a.axhline(0, color="#889ba4", lw=0.85)
    c.axhline(0, color=DARK, lw=0.9)
    d.set_title("Sensitivity to vortex panel count", loc="left")
    d.set(ylabel=f"Net work ({unit})", xlabel="Chordwise × spanwise panels")
    for load, color in zip(LOADS, colors):
        d.plot(
            range(4),
            [checks[k]["common"][load]["total_J"] * factor for k in PANELS],
            color=color,
            marker="o",
            markersize=5,
        )
    d.set_xticks(range(4), [s.replace("x", " × ") for s in PANELS])
    d.axhline(0, color=DARK, ls="--", lw=0.9)
    d.margins(y=0.18)
    note = (
        "This interval exceeds 0.05 rad in the linear model."
        if panel["max_rotation_rad"] > 0.05
        else "All sampled section rotations stay below 0.05 rad."
    )
    fig.text(
        0.06,
        0.045,
        "Positive work adds structural energy. The vortex lattice follows the recorded motion. "
        + note,
        fontsize=9.6,
        color=RED if panel["max_rotation_rad"] > 0.05 else "#496579",
    )
    _save(fig, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", type=Path)
    g.add_argument("--study", type=Path)
    p.add_argument("--long", action="store_true", help="use the longer interval for a small pulse")
    p.add_argument("--out", type=Path)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    if (a.plot and a.plot.exists()) or (a.out and a.out.exists()):
        p.error("specify new output paths")
    if a.run:
        if a.out is None:
            p.error("specify --out to save checks and curves")
        data = collect(a.run, a.long)
        save_json(a.out, data)
    else:
        if a.out or a.long or not a.plot:
            p.error("supply --study with --plot only")
        data = json.loads(a.study.read_text())
    if a.plot:
        render(data, a.plot)


if __name__ == "__main__":
    main()
