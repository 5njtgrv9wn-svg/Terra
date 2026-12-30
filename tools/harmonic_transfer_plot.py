"""Redraw the prescribed-motion and crossing figures directly from the archived reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

INK = "#16334b"
MUTED = "#536a7d"
METHODS = {
    "roma": ("Roma", "#087e8b"),
    "bao5": ("Bao 5", "#8051a0"),
    "sharp": ("Sharp", "#bd4c2b"),
}
LABELS = {
    "base6": "6 m/s  ·  24/c",
    "base9": "9 m/s  ·  24/c",
    "fine9": "9 m/s  ·  32/c",
    "large9": "9 m/s  ·  24/c\n4× amplitude",
    "shift9": "9 m/s  ·  24/c\n+0.03 cell",
}


def style(ax, *, grid):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=9, pad=5)
    ax.grid(axis=grid, color="#e1e8ee", lw=0.8)


def key(fig, handles=()):
    from matplotlib.lines import Line2D

    rows = [Line2D([], [], marker="o", color=c, label=n, lw=0, ms=6) for n, c in METHODS.values()]
    rows.append(Line2D([], [], marker="D", color=INK, label="Thin plate", lw=0, ms=5))
    fig.legend(
        handles=[*rows, *handles],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.983, 0.866),
        labelcolor=INK,
        ncol=len(rows) + len(handles),
        fontsize=9,
        columnspacing=1.5,
        handletextpad=0.4,
    )


def work_figure(table, plt):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(12, 6.3), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.975, bottom=0.17, top=0.73, wspace=0.14)
    fig.text(0.04, 0.92, "Does the flow supply energy?", weight="bold", size=20, color=INK)
    fig.text(
        0.042,
        0.866,
        "Left of zero, the fluid damps the motion. Right of zero, it supplies energy.",
        size=11,
        color=MUTED,
    )
    key(fig, [Line2D([], [], marker="o", ms=10, mfc="none", color=INK, lw=0, label="Combined run")])
    specs = [("heave", "Heave"), ("pitch", "Pitch"), ("mixed", "Heave + pitch")]
    for ax, (field, title) in zip(axes, specs):
        style(ax, grid="x")
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title, color=INK, weight="bold", pad=10)
        for row, name in enumerate(LABELS):
            if row % 2 == 0:
                ax.axhspan(row - 0.5, row + 0.5, color="#f4f7fa", lw=0, zorder=-1)
            y = row - 0.30
            ax.scatter(table[name, "roma"]["theory"][field], y, s=25, marker="D", color=INK)
            for method, (_, color) in METHODS.items():
                item = table[name, method]
                y += 0.20
                x, x0 = item["measured"][field], item["previous"][field]
                ax.plot([x0, x], [y, y], color=color, lw=1.8)
                ax.scatter([x], [y], color=color, s=27, zorder=3)
                if field == "mixed" and "combined" in item:
                    ax.scatter(
                        [item["combined"]["measured"]],
                        [y],
                        facecolors="none",
                        edgecolors=color,
                        s=104,
                        lw=1.2,
                        zorder=4,
                    )
        ax.set_ylim(len(LABELS) - 0.45, -0.55)
        ax.margins(x=0.10)
    axes[0].set_yticks(np.arange(len(LABELS)), list(LABELS.values()))
    fig.text(0.55, 0.085, r"Work per cycle / $(\pi q S c A^2)$", color=INK, ha="center", size=11)
    fig.text(
        0.042,
        0.027,
        "Dots use the last three periods. Lines extend to the preceding two. "
        "Open circles test the combined-motion prediction.",
        color=MUTED,
        size=9,
    )
    return fig


def complex_figure(table, plt):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.1))
    fig.subplots_adjust(left=0.10, right=0.965, bottom=0.135, top=0.762, hspace=0.36, wspace=0.22)
    fig.text(0.04, 0.929, "In-phase and quadrature loads", weight="bold", size=20, color=INK)
    fig.text(
        0.042,
        0.878,
        "9 m/s  ·  24 cells per chord  ·  14 Hz  ·  Moment about 40% chord",
        color=MUTED,
    )
    key(fig, [Line2D([], [], marker="x", color=INK, lw=0, label="Static translation")])
    for row, load in enumerate(("Lift coefficient", "Moment coefficient")):
        for col, motion in enumerate(("heave h/b", "pitch in radians")):
            ax = axes[row, col]
            style(ax, grid="both")
            ax.set_title(f"{load} per unit {motion}", color=INK, pad=9, size=11, weight="bold")
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.axvline(0, color=MUTED, lw=0.8)
            for method, (_, color) in METHODS.items():
                data = table["base9", method]
                if col == 0:
                    static = data["translation_only"]["harmonic_gain"][row]
                    ax.scatter(static, 0, marker="x", s=45, color=color, zorder=3)
                for field in ("measured", "theory"):
                    if field == "theory" and method != "roma":
                        continue
                    c = data[field]["coefficients"]
                    v = c["real"][row][col], c["imag"][row][col]
                    hue = color if field == "measured" else INK
                    ax.plot([0, v[0]], [0, v[1]], lw=1.3, color=hue, alpha=0.75)
                    ax.scatter(*v, marker="o" if field == "measured" else "D", s=36, color=hue)
            ax.margins(x=0.12, y=0.12)
    fig.text(0.028, 0.45, "Quadrature component", rotation=90, va="center", color=INK)
    fig.text(0.52, 0.072, "In-phase component", color=INK, ha="center")
    fig.text(
        0.04,
        0.022,
        "The imposed displacement is a sine. Positive quadrature leads it by a quarter cycle. "
        "Each panel has its own scales.",
        color=MUTED,
        size=9,
    )
    return fig


def crossing_figure(report, plt):
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 7.3), sharex=True)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.16, top=0.78, hspace=0.24)
    fig.text(
        0.043, 0.92, "When the first lattice site changes sides", size=19, color=INK, weight="bold"
    )
    fig.text(
        0.045,
        0.862,
        "Sharp section  ·  9 m/s  ·  24 cells per chord  ·  "
        "Shading marks a different count of interior sites.",
        color=MUTED,
        size=11,
    )
    budget = report["budget"]
    n = budget["steps_per_period"]
    data = budget["phase_samples"]
    phase = np.asarray(data["step"]) / n
    for ax in axes:
        style(ax, grid="y")
        ax.set_xlim(0, 1)
        ax.axhline(0, color=MUTED, lw=0.75)
        for start, end in budget["changed_site_intervals"]:
            ax.axvspan(start / n, end / n, fc="#e0e9f0", lw=0, zorder=-1)
    for name, color in [("below", "#087e8b"), ("above", "#bd4c2b")]:
        case = report["cases"][name]
        label = f"{np.rad2deg(case['pitch_rad']):.5f}° pitch, work {case['record']['work']:+.3f}"
        axes[0].plot(phase, data[name + "_lift"], color=color, label=label, lw=1.75)
    axes[0].set_ylabel(r"Lift gain  $C_L/A$", color=INK, labelpad=6)
    h, p = np.asarray(data["cumulative_heave"]), np.asarray(data["cumulative_pitch"])
    axes[1].plot(phase, h + p, color=INK, lw=2, label="Total change")
    axes[1].plot(phase, h, color="#bd4c2b", lw=1.7, ls="--", label="Heave")
    axes[1].plot(phase, p, color="#8051a0", lw=1.7, label="Pitch")
    axes[1].set_ylabel("Cumulative change\nin normalized work", color=INK, labelpad=8)
    axes[1].set_xticks(np.linspace(0, 1, 11))
    axes[1].set_xlabel("Fraction of one period", color=INK, labelpad=6)
    for ax in axes:
        ax.legend(
            frameon=False,
            loc="lower left",
            bbox_to_anchor=(-0.01, 0.98),
            ncol=3,
            fontsize=9,
            handlelength=3,
            labelcolor=INK,
        )
    fig.text(
        0.043,
        0.035,
        "Phase averages over the last three periods. The lower panel "
        "subtracts the smaller-amplitude response from the larger one.",
        size=9,
        color=MUTED,
    )
    return fig


def draw(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "budget" in report:
        fig = crossing_figure(report, plt)
        fig.savefig(output, dpi=160, facecolor="white")
        plt.close(fig)
        return
    table = {(row["tag"], row["method"]): row for row in report["groups"]}
    for make, suffix in [(work_figure, ""), (complex_figure, "-complex")]:
        fig = make(table, plt)
        fig.savefig(output.with_name(output.stem + suffix + ".png"), dpi=160, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text(encoding="utf-8")), args.out)
