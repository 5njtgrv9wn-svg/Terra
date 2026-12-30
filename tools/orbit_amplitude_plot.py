"""Replot amplitude-dependent aerodynamic work from an archived sharp-wall study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.beam_orbit import SETTLE
from tools.beam_study import _close
from tools.orbit_amplitude import table

FILL = ("#176789", "#18928b", "#7e65b8", "#d18f2a", "#bf482e")
INK = "#18354b"


def phases(events, count, n):
    steps = np.asarray(events) * n / 360
    nearest = np.rint(steps).astype(int)
    if (
        steps.shape != (count,)
        or np.any(np.diff(nearest) <= 0)
        or np.any(nearest <= 0)
        or np.any(nearest > n)
    ):
        raise ValueError("invalid crossing list")
    _close(steps, nearest, "crossing schedule")
    return nearest - 1


def verify(study):
    rows = study["runs"]
    base = study["base"]
    n = base["steps_per_period"]
    angle = base["angle_deg"]
    if (
        len(rows) < 2
        or not np.isfinite(angle)
        or angle <= 0
        or n < 257
        or base["beam"]["wall"] != "sharp"
        or base.get("pilot")
    ):
        raise ValueError("need complete comparable sharp orbits")
    last = np.inf
    points = []
    for row in rows:
        a = row["angle_deg"]
        if not 0 < a < last or (not points and a != angle):
            raise ValueError("invalid angle order")
        last = a
        factor = angle / a
        _close(factor, row["scale"], "amplitude scale")
        cycles = row["cycles"]
        if not cycles or [c["period"] for c in cycles] != list(
            range(SETTLE + 1, SETTLE + base["periods_scored"] + 1)
        ):
            raise ValueError("missing periods")
        for cycle in cycles:
            for k in ("bending_J", "torsion_J", "total_J"):
                _close(cycle["scaled"][k], cycle["exterior"][k] * factor**2, "work scaling")
            w = cycle["scaled"]
            _close(w["total_J"], w["bending_J"] + w["torsion_J"], "component sum")
            if not 0 <= cycle["nonharmonic"] <= 1 + 1e-9:
                raise ValueError("invalid residual")
        avg = np.mean([c["scaled"]["total_J"] for c in cycles])
        disp = row["display"]
        x = disp["phase_deg"]
        y = np.asarray(disp["mean_cumulative_J"])
        _close(x, np.rint(np.linspace(0, n, 257)) * 360 / n, "display phases")
        if (
            y.shape != (257,)
            or not np.isfinite(y).all()
            or len(disp["scaled_phase_mean_CL"]) != 256
            or not np.isfinite(disp["scaled_phase_mean_CL"]).all()
        ):
            raise ValueError("incomplete orbit display")
        _close(y[[0, -1]], np.array([0.0, avg]), "integrated work")
        split = row["phase_work"]
        constant = np.asarray(split["mean_load_cumulative_J"])
        centered = np.asarray(split["centered_cumulative_J"])
        if constant.shape != y.shape or centered.shape != y.shape:
            raise ValueError("incomplete mean split")
        _close(constant + centered, y, "phase trace")
        _close(constant[[0, -1]], np.zeros(2), "constant component endpoint")
        _close(split["mean_load_net_J"], np.zeros(len(cycles)), "mean load net")
        _close(
            split["centered_net_J"],
            np.array([c["scaled"]["total_J"] for c in cycles]),
            "mean-free totals",
        )
        c = row["crossing"]
        xyz = row["changed_xyz"]
        if (
            c["covered"] != c["uncovered"]
            or c["changing_sites"] != len(xyz)
            or len({tuple(z) for z in xyz}) != len(xyz)
            or any(len(z) != 3 for z in xyz)
            or c["steps_with_change"] > c["covered"] * 2
            or (not c["changing_sites"]) != (not c["steps_with_change"])
        ):
            raise ValueError("inconsistent site counts")
        selected = phases(disp["change_phase_deg"], c["steps_with_change"], n)
        if not points:
            origin = avg
            origin_hits = selected
        comparison = row["comparison"]
        if comparison["steps_per_period"] != n:
            raise ValueError("unexpected clock")
        _close(comparison["delta_mean_J"], avg - origin, "relative work")
        if [v["radius_steps"] for v in comparison["windows"]] != [0, 1, 5, 20]:
            raise ValueError("missing event windows")
        for item in comparison["windows"]:
            radius = item["radius_steps"]
            hits = np.union1d(origin_hits, selected)
            ix = (hits[:, None] + np.arange(-radius, radius + 1)) % n
            _close(len(np.unique(ix)) / n, item["fraction_of_period"], "event window width")
            _close(
                item["mean_change_inside_J"] + item["mean_change_outside_J"],
                avg - origin,
                "work split",
            )
        points.append(
            dict(
                angle=a,
                x=x,
                y=y * 1e6,
                centered=centered * 1e6,
                mean=avg * 1.0e6,
                events=disp["change_phase_deg"],
                sites=c["changing_sites"],
                residual=np.mean([v["nonharmonic"] for v in cycles]),
            )
        )
    return points[::-1]


def render(study, out):
    import matplotlib.pyplot as plt

    points = verify(study)
    title = study["base"]
    count = len(points)
    idx = np.arange(count)
    # Curves that overlap after subtracting a steady load remain separate in the bar chart.
    colors = [FILL[int(i)] for i in np.rint(np.linspace(0, len(FILL) - 1, count))]
    fig = plt.figure(figsize=(11.6, 7.55), facecolor="white")
    grid = fig.add_gridspec(
        3,
        2,
        width_ratios=[0.86, 1.53],
        height_ratios=[3, 3, 1.1],
        left=0.076,
        right=0.966,
        bottom=0.123,
        top=0.763,
        hspace=0.305,
        wspace=0.27,
    )
    left = fig.add_subplot(grid[:, 0])
    top = fig.add_subplot(grid[0, 1])
    center = fig.add_subplot(grid[1, 1], sharex=top, sharey=top)
    bottom = fig.add_subplot(grid[2, 1], sharex=top)
    for ax in (left, top, center, bottom):
        ax.spines[:].set_visible(False)
        ax.tick_params(labelcolor=INK, labelsize=9, length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is left else "x", color="#dee7ec", lw=0.85)
    for ax in (left, top, center):
        ax.axhline(0, lw=0.95, color="#8498a4")
    labels = [f"{p['angle']:.3f}°" for p in points]
    totals = [p["mean"] for p in points]
    yspan = max(max(abs(v) for v in totals), 0.1)
    left.bar(idx, totals, color=colors, width=0.63)
    left.set_xticks(idx, labels, rotation=28, ha="right")
    left.set_ylabel("Scaled work (µJ)", color=INK)
    left.set_ylim(min(0, min(totals)) - 0.23 * yspan, max(0, max(totals)) + 0.23 * yspan)
    top.set_ylabel("Scaled work (µJ)", color=INK)
    left.set_title(
        "Net work per cycle", loc="left", color=INK, fontsize=12, fontweight="bold", pad=12
    )
    top.set_title(
        "Cumulative work through one cycle",
        loc="left",
        color=INK,
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    center.set_title(
        "After subtracting each period’s steady load",
        loc="left",
        color=INK,
        fontsize=11,
        fontweight="bold",
        pad=7,
    )
    center.set_ylabel("Scaled work (µJ)", color=INK)
    for ax in (top, center):
        ax.tick_params(labelbottom=False)
    bottom.set_yticks(idx, [f"{v['angle']:.3f}°   {v['sites']}" for v in points])
    bottom.tick_params(axis="y", labelsize=7.6)
    bottom.set_ylim(-0.5, count - 0.5)
    bottom.set_ylabel("Changed\nsites", color=INK, fontsize=9)
    bottom.set_xlabel("Phase of imposed motion (degrees)", color=INK)
    bottom.set_xticks(np.arange(0, 361, 60))
    bottom.set_xlim(0, 360)
    for i, (r, color) in enumerate(zip(points, colors)):
        mag = r["mean"]
        left.text(
            i,
            mag + np.copysign(0.04 * yspan, mag),
            f"{mag:+.1f}",
            ha="center",
            va="bottom" if mag >= 0 else "top",
            color=INK,
            fontsize=9,
        )
        top.plot(
            r["x"],
            r["y"],
            color=color,
            lw=1.8,
            ls="--" if i % 2 else "-",
            zorder=count + 2 - i,
            label=labels[i],
        )
        center.plot(
            r["x"],
            r["centered"],
            color=color,
            lw=1.75,
            ls="--" if i % 2 else "-",
            zorder=count + 2 - i,
        )
        bottom.hlines(i, 0, 360, colors=color, alpha=0.20, lw=1)
        bottom.vlines(r["events"], i - 0.37, i + 0.37, colors=color, lw=0.7)
    fig.legend(
        *top.get_legend_handles_labels(),
        ncol=count,
        loc="upper left",
        bbox_to_anchor=(0.071, 0.867),
        fontsize=9,
        frameon=False,
        borderaxespad=0,
    )
    top.margins(y=0.095)
    fig.text(
        0.076,
        0.933,
        "Does aerodynamic work scale with the square of the motion?",
        color=INK,
        fontweight="bold",
        fontsize=16,
    )
    level = title["beam"]["cells_per_chord"]
    scale = title["angle_deg"]
    fig.text(
        0.076,
        0.887,
        f"Sharp wall   •   {level} cells per chord   •   {study['reference']['frequency_Hz']:.3f} Hz   •   Work scaled to {scale:.3f}° of twist",
        fontsize=10,
        color="#456176",
    )
    fig.text(
        0.076,
        0.023,
        "Positive work adds energy to the wing. The colored ticks mark steps when the moving wall covers or releases lattice sites.",
        fontsize=9,
        color=INK,
    )
    fig.savefig(out, dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    data = json.loads(a.study.read_text())
    if a.plot:
        if a.plot.exists():
            p.error("use a new path for the plot")
        render(data, a.plot)
    else:
        verify(data)
    print(table(data))


if __name__ == "__main__":
    main()
