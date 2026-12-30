"""Show when otherwise matched rotating and linear cantilevers part ways."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.beam_study import _close


def checked(record):
    """Keep the physical axes, accepted extrema and actual pulse strengths."""
    cfg = record["case"]
    trace = record["trace"]
    t = np.asarray(trace["time_s"])
    if (
        cfg.get("beam_motion") != "rotating"
        or t.ndim != 1
        or len(t) < 500
        or not np.isfinite(t).all()
        or t[0] <= 0
        or np.min(np.diff(t)) <= 0
        or np.max(np.diff(t)) > 0.005
        or abs(t[-1] - 1.5) > 1e-4
        or cfg["gust_cycles"] != 1
        or cfg["gust_frequency_Hz"] != 8
    ):
        raise ValueError("expected matched 1.5 s cantilever histories")
    series = {}
    for name in ("linear", "rotating"):
        score = record["runs"][name]["summary"]
        series[name] = {}
        for field, peak in (
            ("twist_deg", "peak_twist_deg"),
            ("tip_z_m", "peak_tip_m"),
            ("max_rotation_rad", "max_rotation_rad"),
        ):
            y = np.asarray(trace[name][field])
            if y.shape != t.shape or not np.isfinite(y).all():
                raise ValueError("invalid beam trace")
            _close(max(abs(y)), score[peak], field)
            series[name][field] = y
    return t, series


def paired(left, right):
    cfg, ref = dict(left["case"]), dict(right["case"])
    lo, hi = cfg.pop("gust_amplitude_m_s"), ref.pop("gust_amplitude_m_s")
    if not 0 < lo < hi or cfg != ref or left["astra_sha256"] != right["astra_sha256"]:
        raise ValueError("specify increasing pulse amplitudes on the same model and ASTRA build")
    return checked(left), checked(right)


def render(small, large, dest):
    from tools.figures import BLUE, DARK, PALE, RED, TEAL, _heading, _save, plt, style

    data = paired(small, large)
    cfg = small["case"]
    style()
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.25))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.806, bottom=0.145, wspace=0.26, hspace=0.55)
    _heading(
        fig,
        "The same cantilever with two descriptions of section motion",
        f"{cfg['speed_m_s']:g} m/s    ·    {cfg['cells_per_chord']} cells per chord    ·    "
        "one 8 Hz gust ending at 0.125 s    ·    signed twist, positive nose up",
    )
    for j, (record, (t, curves)) in enumerate(zip((small, large), data)):
        amplitude = record["case"]["gust_amplitude_m_s"]
        for i, (lo, hi, label) in enumerate(
            ((0.15, 0.80, "After the gust"), (0.80, 1.50, "Late response"))
        ):
            ax = axes[i, j]
            ax.set_title(f"{label}   /   {amplitude:g} m/s pulse", loc="left")
            ax.set(xlabel="Time (s)", ylabel="Tip twist (°)", xlim=(lo, hi))
            ax.axhline(0, color="#b4c4cd", lw=0.8)
            inside = (lo - 0.005 <= t) & (t <= hi + 0.005)
            for kind, name, colour, line in (
                ("linear", "Linear", BLUE, "-"),
                ("rotating", "Rotating", TEAL, "--"),
            ):
                y = curves[kind]["twist_deg"]
                ax.plot(t[inside], y[inside], line, label=name, color=colour)
            ax.ticklabel_format(axis="y", style="plain")
            if i == 0:
                ax.legend(loc="upper left", fontsize=9)
            above = curves["linear"]["max_rotation_rad"] > 0.05
            if above.any() and t[above][0] < hi:
                start = max(lo, t[above][0])
                ax.axvspan(start, hi, color=PALE, zorder=-2)
                ax.text(
                    start + 0.01,
                    0.05,
                    "Linear angle limit crossed",
                    color=RED,
                    transform=ax.get_xaxis_transform(),
                    fontsize=9,
                )
    fig.text(
        0.05,
        0.042,
        "Each panel has its own vertical scale. Shading begins at the first plotted linear frame exceeding 0.05 rad at any station.",
        color=DARK,
        fontsize=9.4,
    )
    _save(fig, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("small", type=Path)
    p.add_argument("large", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    render(json.loads(a.small.read_text()), json.loads(a.large.read_text()), a.out)


if __name__ == "__main__":
    main()
