"""Render whole-trajectory material maps and stress histories from the checked audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter

from terra.mesh import chord_stations
from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

TAGS = {
    "solid": "Solid",
    "harmonic-final": "Vibration cut",
    "compliance": "Compliance cut",
    "stress": "Reinforced cut",
    "clean-harmonic": "A · Vibration",
    "clean-stress": "B · Stress",
}


def render(runs, level, out):
    style()
    rows = [
        (title, runs[f"{tag}-n{level}-full"])
        for tag, title in TAGS.items()
        if f"{tag}-n{level}-full" in runs
    ]
    n = len(rows)
    if n < 2:
        raise ValueError("at least two monitored designs required at this level")
    steps = {r["verified_samples"] for _, r in rows}
    snapshots = {r["verified_snapshots"] for _, r in rows}
    if len(steps) != 1 or len(snapshots) != 1:
        raise ValueError("inconsistent sampling rates")
    dt = rows[0][1]["dt_s"]
    if any(r["dt_s"] != dt for _, r in rows):
        raise ValueError("a common time step is required")
    ns = steps.pop()
    fig, axes = plt.subplots(
        n,
        4,
        figsize=(14.5, 3.3 + 1.87 * n),
        squeeze=False,
        gridspec_kw={"width_ratios": [1, 1, 1, 1.5]},
    )
    fig.subplots_adjust(left=0.148, right=0.977, top=0.80, bottom=0.20, wspace=0.27, hspace=0.37)
    _heading(
        fig,
        "Where does the wing carry load?",
        f"Clamped NACA 0012    /    {level} fluid cells per chord    /    all {ns:,} accepted steps    /    {snapshots.pop()} stored frames    /    37.5 Hz gust",
    )
    for ax, title in zip(
        axes[0],
        (
            "Retained layers",
            "Share of elastic energy",
            "Peak stress in each column",
            "Largest stress anywhere",
        ),
    ):
        ax.set_title(title, fontsize=11, pad=14)
    last = []
    for row, (label, r) in enumerate(rows):
        maps = r["columns"]
        ic, jc, _ = r["peak_ijk"]
        bounds = [
            (
                np.asarray(maps["cell_count"]),
                BoundaryNorm(np.arange(0.5, 7.5), 6),
                plt.get_cmap("Blues", 6),
            ),
            (100 * np.asarray(maps["energy_fraction"]), LogNorm(0.001, 10), "viridis"),
            (1e-3 * np.asarray(maps["peak_stress_Pa"]), LogNorm(0.2, 150), "inferno"),
        ]
        icount, jcount = bounds[0][0].shape
        s = np.linspace(0, 1, jcount + 1)
        c = chord_stations(icount)
        last = []
        for j, (values, norm, colors) in enumerate(bounds):
            ax = axes[row, j]
            ax.grid(False)
            last.append(ax.pcolormesh(s, c, values, cmap=colors, norm=norm, shading="flat"))
            if j == 2:
                ax.scatter(
                    np.mean(s[jc : jc + 2]),
                    np.mean(c[ic : ic + 2]),
                    s=45,
                    color="none",
                    edgecolors="white",
                    linewidth=0.95,
                )
            ax.set(ylim=(c[-1], c[0]), xlim=(0, 1))
            ax.set_xticks(
                [0, 0.5, 1], labels=["Root", "50%", "Tip"] if row == n - 1 else ["", "", ""]
            )
            ax.set_yticks([0, 0.5, 1], labels=["LE", "½", "TE"] if j == 0 else ["", "", ""])
            ax.tick_params(length=0, labelsize=9, pad=5)
            if j == 0:
                ax.text(-0.76, 0.66, label, fontsize=11, weight="bold", transform=ax.transAxes)
                ax.text(
                    -0.76, 0.49, f"{1e3 * r['mass_kg']:.3f} g", fontsize=10, transform=ax.transAxes
                )
                ax.text(
                    -0.76,
                    0.32,
                    f"{1e3 * r['tip_m']:.3f} mm",
                    fontsize=10,
                    color=TEAL,
                    transform=ax.transAxes,
                )
        a = axes[row, 3]
        tr = r["trace"]
        t = np.asarray(tr["step"]) * dt * 1e3
        a.plot(t, np.asarray(tr["stress_Pa"]) / 1000, c=BLUE, lw=1.2)
        a.scatter(
            np.asarray(tr["sampled_step"]) * dt * 1e3,
            np.asarray(tr["sampled_Pa"]) / 1e3,
            s=7,
            color=DARK,
            zorder=3,
        )
        x = r["peak_step"] * dt * 1000
        y = r["peak_Pa"] * 1e-3
        a.scatter(x, y, color=RED, s=29, zorder=4)
        a.text(
            0.985,
            0.95,
            f"{y:.2f} kPa at {x:.2f} ms",
            transform=a.transAxes,
            color=RED,
            fontsize=9.5,
            weight="bold",
            va="top",
            ha="right",
        )
        a.set_xlim(0, ns * dt * 1e3)
        a.set_ylim(0, 1.25 * y)
        a.set_xticks(np.linspace(0, ns * dt * 1e3, 5))
        a.tick_params(labelsize=9, labelbottom=row == n - 1)
        a.set_ylabel("kPa", fontsize=9, labelpad=2)
        if row == n - 1:
            a.set_xlabel("Physical time  (ms)")
    scales = [
        ([1, 2, 3, 4, 5, 6], "Cells through thickness", "neither"),
        ([0.001, 0.01, 0.1, 1, 10], "Column's share  (%)", "min"),
        ([0.2, 1, 5, 20, 100], "von Mises stress  (kPa)", "both"),
    ]
    for ax, im, (ticks, label, extend) in zip(axes[-1], last, scales):
        bb = ax.get_position()
        bar = fig.colorbar(
            im,
            cax=fig.add_axes([bb.x0, 0.117, bb.width, 0.016]),
            orientation="horizontal",
            extend=extend,
        )
        bar.locator = FixedLocator(ticks)
        bar.formatter = FuncFormatter(lambda value, pos: f"{value:g}")
        bar.update_ticks()
        bar.minorticks_off()
        bar.ax.tick_params(labelsize=8.5)
        bar.set_label(label, fontsize=9)
    fig.text(
        0.06,
        0.026,
        "Tip values are late amplitudes.   White ring = critical column.   Dark dots = stored frames.   Red dot = all-step maximum.   Time plots use independent vertical scales.",
        fontsize=9.5,
        color="#496579",
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--level", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    render(json.loads(args.archive.read_text())["runs"], args.level, args.out)


if __name__ == "__main__":
    main()
