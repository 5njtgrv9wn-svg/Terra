"""Redraw the motion versus registration diagnostic from its compact archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.harmonic_transfer_plot import INK, METHODS, MUTED, style


def legend(fig, top):
    from matplotlib.lines import Line2D

    items = [
        Line2D([], [], marker="o", color=color, lw=0, ms=6, label=name)
        for name, color in METHODS.values()
    ]
    items.extend(
        [
            Line2D([], [], marker="o", mfc="white", mec=INK, lw=0, ms=7, label="Center"),
            Line2D([], [], marker="D", color=INK, lw=0, ms=5, label="Eight-offset mean"),
            Line2D([], [], marker="|", color=INK, lw=0, mew=1.6, ms=10, label="Four-offset means"),
        ]
    )
    fig.legend(
        handles=items,
        ncol=len(items),
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.043, top),
        labelcolor=INK,
        fontsize=9,
        columnspacing=1.6,
        handletextpad=0.5,
    )


def panel_offsets(ax, caption):
    style(ax, grid="y")
    ax.set_title(caption, color=INK, size=11.5, weight="bold", loc="left", pad=12)
    ax.set_xticks([-7, -5, -3, -1, 0, 1, 3, 5, 7])
    ax.set_xlabel("Body height in sixteenths of a cell", color=MUTED, fontsize=9.5)
    ax.axhline(0, color=MUTED, lw=0.85)
    ax.axvspan(-0.5, 0.5, facecolor="#edf2f7", zorder=-2)
    ax.set_xlim(-7.8, 7.8)
    ax.set_ylabel("Signed cycle work", color=MUTED, fontsize=9.5)
    ax.margins(y=0.13)


def panel_range(ax, caption, rows):
    style(ax, grid="x")
    ax.set_title(caption, color=INK, size=11.5, weight="bold", loc="left", pad=12)
    ax.axvline(0, color=MUTED, lw=0.85)
    for i, (_, color, stat) in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f4f7fa", lw=0, zorder=-2)
        ax.plot([stat["minimum"], stat["maximum"]], [i, i], lw=2.1, c=color, alpha=0.5)
        ax.scatter(stat["split_means"], [i, i], s=120, c=color, marker="|", lw=1.65, zorder=2.5)
        ax.scatter(stat["center"], i, s=59, fc="white", ec=color, lw=1.55, zorder=3)
        ax.scatter(stat["mean"], i, s=23, c=color, marker="D", zorder=4)
    ax.set_yticks(range(len(rows)), [name for name, _, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.margins(x=0.09)


def figure(data, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bracket = "bracket_difference" in data
    fig, axes = plt.subplots(
        2 if bracket else 1, 2, squeeze=False, figsize=(11.7, 8.7 if bracket else 5.6)
    )
    fig.subplots_adjust(
        left=0.092,
        right=0.97,
        top=0.765 if bracket else 0.68,
        bottom=0.155 if bracket else 0.21,
        hspace=0.52,
        wspace=0.39,
    )
    fig.text(
        0.043,
        0.925 if bracket else 0.90,
        "One imposed motion on shifted grids",
        color=INK,
        size=19,
        weight="bold",
    )
    fig.text(
        0.045,
        0.878 if bracket else 0.831,
        "24 cells per chord   ·   9 m/s   ·   14.001 Hz   ·   Positive work supplies energy to the section.",
        color=MUTED,
        size=10.5,
    )
    legend(fig, 0.86 if bracket else 0.812)
    table = data["summary"]["fitted"]
    ax = axes[0, 0]
    panel_offsets(ax, "Fitted trajectory at 0.43557°")
    for j, (method, (_, color)) in enumerate(METHODS.items()):
        rows = [v for v in data["records"] if v["method"] == method and v["group"] == "fitted"]
        for r in rows:
            x = r["index"] + 0.145 * (j - 1)
            # Slight horizontal display offset avoids occlusion. Use exact numerator in the data.
            w = r["cycle_work"][-3:]
            ax.plot([x, x], [min(w), max(w)], c=color, lw=1.15)
            ax.scatter(
                x, r["work"], s=34, fc=color if r["index"] else "white", ec=color, lw=1.35, zorder=3
            )
    panel_range(
        axes[0, 1],
        "Spread across the eight shifts",
        [(name, color, table["methods"][method]) for method, (name, color) in METHODS.items()],
    )
    axes[0, 1].set_xlabel("Signed cycle work", color=MUTED, fontsize=9.5)
    if bracket:
        ax = axes[1, 0]
        panel_offsets(ax, "Sharp wall at the two smaller amplitudes")
        for j, (group, label, color, marker) in enumerate(
            (("below", "0.04679°", "#356ea0", "s"), ("above", "0.04870°", "#bd4c2b", "^"))
        ):
            values = {row["index"]: row["work"] for row in data["records"] if row["group"] == group}
            values[0] = data["center_references"][group]["work"]
            xx = np.array(list(values)) + (j - 0.5) * 0.31
            ax.scatter(
                xx, list(values.values()), marker=marker, c=color, s=30, label=label, zorder=3
            )
            ax.scatter(
                xx[-1], values[0], marker=marker, fc="white", ec=color, s=46, lw=1.6, zorder=4
            )
        ax.legend(frameon=False, labelcolor=INK, loc="best", ncol=2, fontsize=8, handletextpad=0.25)
        diff = table["paired_difference"]
        panel_range(
            axes[1, 1],
            "Differences at matched offsets",
            [
                ("Roma − sharp", METHODS["roma"][1], diff["roma_minus_sharp"]),
                ("Bao 5 − sharp", METHODS["bao5"][1], diff["bao5_minus_sharp"]),
                ("Roma − Bao 5", METHODS["roma"][1], diff["roma_minus_bao5"]),
                ("Higher − lower¹", METHODS["sharp"][1], data["bracket_difference"]),
            ],
        )
        axes[1, 1].set_xlabel("Difference in cycle work", color=MUTED, fontsize=9.5)
    fig.text(
        0.043,
        0.063 if bracket else 0.045,
        "Left, symbols at each height are staggered for visibility. Right, horizontal lines span the shifted results.",
        color=MUTED,
        size=9,
    )
    if bracket:
        fig.text(
            0.043,
            0.032,
            "¹ Difference between the two smaller amplitudes. The open center symbols for those amplitudes use archived runs.",
            color=MUTED,
            size=9,
        )
    fig.savefig(out, dpi=175)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    config = p.parse_args()
    figure(json.loads(config.report.read_text(encoding="utf-8")), config.out)


if __name__ == "__main__":
    main()
