"""Replot startup, pressure-volume consistency, and coupled wing changes from an audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tools import figures as f


def panels(title, subtitle):
    f.style()
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.3))
    fig.subplots_adjust(left=0.093, bottom=0.095, right=0.956, top=0.804, hspace=0.57, wspace=0.27)
    f._heading(fig, title, subtitle)
    return fig, ax.ravel()


def signal(ax, trace, key, name, color, *, factor=1, ls="-"):
    ax.plot(
        np.asarray(trace["time_s"]) * 1000,
        factor * np.asarray(trace[key]),
        label=name,
        color=color,
        ls=ls,
    )


def finish(fig, axes, names, dest, duration):
    for ax, (title, unit) in zip(axes, names):
        ax.set_title(title, loc="left")
        ax.set(xlim=(0, duration), ylabel=unit, xlabel="Time (ms)")
        ax.legend(loc="best", fontsize=8.8, handlelength=2.1)
    f._save(fig, dest)


def startup(data, dest):
    fig, ax = panels(
        "What loads the internal walls during startup?",
        "Three-dimensional wing   /   1.6 ms inlet ramp   /   a shorter physical step also changes the exterior sound speed",
    )
    traces = data["traces"]
    for key, name, col, style in [
        ("grid", "16 cells, 2 µs", f.BLUE, "-"),
        ("half", "16 cells, 1 µs", f.RED, "-"),
        ("outer32", "32 cells, 2 µs", f.TEAL, "--"),
        ("both32", "32 cells, 1 µs", f.GOLD, "--"),
    ]:
        if key in traces:
            signal(ax[0], traces[key], "upper_p_Pa", name, col, ls=style, factor=1e-3)
            signal(ax[3], traces[key], "tip_z_m", name, col, ls=style, factor=1e3)
    for k, label, col in [("front", "Front", f.BLUE), ("aft", "Aft", f.TEAL)]:
        signal(ax[1], traces["grid"], k + "_mean_Pa", label, col, factor=1e-3)
    for name, label, col, style in [
        ("empty", "Empty", f.GOLD, "-"),
        ("grid", "Viscous", f.BLUE, "-"),
        ("acoustic", "Acoustic", f.RED, "--"),
    ]:
        signal(ax[2], traces[name], "cell_stress_Pa", label, col, ls=style, factor=1e-3)
    for a in ax:
        a.axvspan(0, 1.6, alpha=0.20, color="#c2d3da", lw=0)
    finish(
        fig,
        ax,
        [
            ("Above the wing", "Gauge pressure (kPa)"),
            ("Inside the wing   /   16 cells, 2 µs", "Mean gauge pressure (kPa)"),
            ("Peak stress   /   16 cells, 2 µs", "von Mises (kPa)"),
            ("Vertical motion", "Tip displacement (mm)"),
        ],
        dest,
        4,
    )


def response(data, dest):
    fig, ax = panels(
        "Two sealed chambers in a flexible wing",
        "16 ms inlet ramp   /   37.5 Hz gust   /   the exterior and both interior solvers converge with the solid at each step",
    )
    traces = data["traces"]
    cuts = sorted(k for k in traces if k.startswith("cut-"))
    viscous = "impulse-long" if "impulse-long" in traces else "grid-long"
    choices = [(viscous, "Viscous", f.BLUE, "-"), ("acoustic-long", "Acoustic", f.RED, "--")]
    if cuts:
        choices.append((cuts[-1], "Braced cut " + str(int(cuts[-1].split("-")[1])), f.TEAL, "-"))
    if "automatic" in traces:
        choices.append(("automatic", "Automatic supports", f.GOLD, "--"))
    for key, name, col, style in choices:
        signal(ax[0], traces[key], "tip_z_m", name, col, ls=style, factor=1e3)
        signal(ax[1], traces[key], "cell_stress_Pa", name, col, ls=style, factor=1e-3)
        for i, chamber in enumerate(["front", "aft"]):
            signal(ax[i + 2], traces[key], chamber + "_mean_Pa", name, col, ls=style)
    for a in ax:
        a.axvspan(0, 16, alpha=0.20, color="#c2d3da", lw=0)
    finish(
        fig,
        ax,
        [
            ("Vertical motion", "Tip displacement (mm)"),
            ("Peak stress", "von Mises (kPa)"),
            ("Front chamber", "Mean gauge pressure (Pa)"),
            ("Aft chamber", "Mean gauge pressure (Pa)"),
        ],
        dest,
        80,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path)
    p.add_argument("--startup", type=Path)
    p.add_argument("--response", type=Path)
    args = p.parse_args()
    if not (args.startup or args.response):
        p.error("select --startup or --response")
    data = json.loads(args.audit.read_text())
    if args.startup:
        startup(data, args.startup)
    if args.response:
        response(data, args.response)


if __name__ == "__main__":
    main()
