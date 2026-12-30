"""Draw the vertical alignment check from its published JSON, without a solver."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def draw(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    table = {(s["n"], s["wall"], s["speed"]): s for s in report["groups"]}
    ink, muted = "#18314a", "#566a80"
    colors = {"diffuse": "#087e8b", "sharp": "#ba4a2d"}
    fig, panels = plt.subplots(2, 3, figsize=(12, 7.1), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.087, bottom=0.16, right=0.975, top=0.756, hspace=0.19, wspace=0.12)
    fig.text(
        0.048, 0.93, "Lift and moment from grid alignment", fontsize=20, color=ink, weight="bold"
    )
    fig.text(
        0.05,
        0.879,
        "Zero incidence  ·  Moment about 40% chord  ·  Mean of the last six chord transits",
        color=muted,
        fontsize=11,
    )
    keys = ("CL", "CM_ea")
    for col, n in enumerate((16, 24, 32)):
        events = table[n, "sharp", 6]["events"]
        panels[0, col].set_title(f"{n} cells per chord", color=ink, weight="bold", pad=10)
        for i, key in enumerate(keys):
            ax = panels[i, col]
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors=muted, pad=5, labelsize=9)
            ax.grid(axis="y", color="#e4e9ef", linewidth=0.7)
            ax.axhline(0, color=muted, linewidth=0.9)
            ax.set_xlim(-0.001, 0.031)
            ax.set_xticks([0.0, 0.01, 0.02, 0.03], ["0", "0.01", "0.02", "0.03"])
            for event in events:
                ax.axvline(event["d"], color="#9ba8b7", linestyle="--", linewidth=1.1)
            for wall, color in colors.items():
                for speed in (6, 9):
                    data = table[n, wall, speed]
                    pairs = data["pairs"]
                    x = np.array([0] + [row["d"] for row in pairs])
                    y = 1000 * np.array([data["zero"][key]] + [row[key] for row in pairs])
                    spread = 1000 * np.array([0] + [row["std_" + key] for row in pairs])
                    ax.vlines(x, y - spread, y + spread, lw=1.5, alpha=0.45, color=color)
                    # Do not imply a resolved continuous branch between two rows.
                    cuts = np.searchsorted(x, [e["d"] for e in data["events"]])
                    if speed == 6:
                        for branch in np.split(np.arange(len(x)), cuts):
                            ax.plot(x[branch], y[branch], lw=1.4, color=color)
                    ax.scatter(
                        x,
                        y,
                        s=40 if speed == 6 else 9,
                        edgecolors=color,
                        facecolors="white" if speed == 6 else color,
                        linewidths=1.15 if speed == 6 else 0,
                        zorder=4 if speed == 6 else 5,
                    )
    panels[0, 0].set_ylabel("Lift coefficient × 1,000", color=ink, labelpad=9)
    panels[1, 0].set_ylabel("Moment coefficient × 1,000", color=ink, labelpad=9)
    handles = [Line2D([], [], lw=2.4, color=v, label=k.title()) for k, v in colors.items()]
    handles += [
        Line2D([], [], lw=0, color=ink, marker="o", mfc="white", label="6 m/s"),
        Line2D([], [], lw=0, color=ink, marker="o", markersize=4, label="9 m/s"),
        Line2D([], [], lw=1.2, color="#9ba8b7", ls="--", label="Change in occupied row"),
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.982, 0.834),
        frameon=False,
        ncol=5,
        fontsize=9,
        labelcolor=ink,
    )
    fig.text(0.53, 0.083, "Upward section displacement in grid cells", color=ink, ha="center")
    fig.text(
        0.049,
        0.025,
        "Each point pairs opposite offsets. Bars show ±1 temporal standard deviation. "
        "The speeds often overlap.",
        fontsize=9,
        color=muted,
    )
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text(encoding="utf-8")), args.out)
