"""Draw the archived startup-load and chamber-resolution comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools import figures as f


def panel(title, subtitle):
    f.style()
    fig, ax = f.plt.subplots(2, 2, figsize=(12.2, 8.6))
    fig.subplots_adjust(left=0.089, right=0.96, bottom=0.116, top=0.768, hspace=0.62, wspace=0.285)
    f._heading(fig, title, subtitle)
    return fig, ax


def finish(fig, first, note, dest):
    handles, labels = first.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=len(labels),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.878),
        fontsize=9.6,
        columnspacing=1.65,
    )
    fig.text(0.055, 0.025, note, color="#496579", fontsize=9)
    f._save(fig, dest)


def histories(ax, trace, peak, title, color, style="-"):
    t = np.array(trace["time_s"]) * 1e3
    stress = np.array(trace["cell_stress_Pa"]) * 0.001
    args = dict(color=color, ls=style, lw=1.65, label=title)
    ax[0].plot(t, stress, **args)
    ax[0].plot(
        1e3 * peak["peak_stress_s"],
        1e-3 * peak["peak_stress_Pa"],
        "o",
        color=color,
        ms=5.3,
        mec="white",
        mew=0.6,
    )
    ax[1].plot(t, 1e3 * np.array(trace["tip_z_m"]), **args)


def time_labels(ax, stop=16):
    for a, title, ylabel, end in zip(
        ax,
        ("Largest stress in the solid", "Vertical motion at the tip"),
        ("von Mises stress (kPa)", "Displacement (mm)"),
        (16, stop),
    ):
        a.set_title(title, loc="left")
        a.set(xlim=(0, end), xlabel="Time (ms)", ylabel=ylabel)
        a.axhline(0, color="#738996", lw=0.65)


def event(d, dest):
    fig, ax = panel(
        "What changes when the optimizer sees the startup load?",
        "Three fully coupled releases   /   two viscous chambers and an exterior gust   /   common supports and volume cap for the cuts",
    )
    q = d["feedback"]
    for k, label, c in [
        ("source", "Uncut hollow wing", "#657e94"),
        ("regular", "64 later loads", f.RED),
        ("augmented", "Later loads plus the early peak", f.TEAL),
    ]:
        r = q["runs"][k]
        peak = dict(r["peak"], peak_stress_s=r["peak_stress_s"])
        histories(ax[0], q["traces"][k], peak, label, c)
    time_labels(ax[0], 80)
    a, b = ax[1]
    for name, scale, color, label in [
        ("removed", -1, f.RED, "Removed"),
        ("restored", 1, f.TEAL, "Restored"),
    ]:
        ids = np.array(d[name])
        ij, count = np.unique(ids // 6, return_counts=True)
        x, y = ij % 16, ij // 16
        a.scatter(x, y, c=color, s=155, marker="s", label=label)
        for i, j, n in zip(x, y, count):
            a.text(
                i,
                j,
                f"{scale * n:+}",
                ha="center",
                va="center",
                color="white",
                fontsize=7,
                weight="bold",
            )
    a.set(
        xticks=range(0, 16, 2),
        yticks=range(0, 12, 2),
        xlim=(-0.7, 15.7),
        ylim=(-0.75, 11.75),
        xlabel="Span index from root",
        ylabel="Chord index from nose",
    )
    a.set_title("Changed cells in each column", loc="left")
    a.legend(loc="upper left", ncol=2, fontsize=8.7, handletextpad=0.3, columnspacing=1.3)
    for k, c, label, offset in [
        ("regular", f.RED, "64 later loads", -0.18),
        ("augmented", f.TEAL, "With early peak", 0.18),
    ]:
        cost = d["designs"][k]["compliance"]
        y = [1e6 * cost[x + "_J"] for x in ("event", "regular_mean", "combined_mean")]
        bars = b.bar(np.arange(3) + offset, y, 0.34, color=c, label=label)
        b.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2)
    b.set_xticks(np.arange(3), ["Early peak", "Later mean", "All 65 mean"])
    b.set(ylim=(0, 165), ylabel="Static compliance (µJ)")
    b.set_title("Both cuts under the same loads", loc="left")
    b.grid(axis="x", visible=False)
    b.legend(loc="upper right", fontsize=8.7)
    finish(
        fig,
        ax[0, 0],
        "The lower panels compare the two cuts. Each number in the map counts cells through the thickness. The skins stay fixed.",
        dest,
    )


def resolution(d, dest):
    fig, ax = panel(
        "Is the stress reduction sensitive to resolution?",
        "Identical solid   /   time step and viscous chamber spacing halved together   /   first 16 ms only",
    )
    levels = (("original", "2 µs", f.BLUE), ("refined", "1 µs", f.TEAL))
    for level, clock, color in levels:
        for condition, name, style in [("dry", "Unfilled", "--"), ("filled", "Trapped air", "-")]:
            p = d["pairs"][condition][level]
            histories(ax[0], p["trace"], p, f"{clock} · {name}", color, style)
    time_labels(ax[0])
    left, right = ax[1]
    for i, (level, _, color) in enumerate(levels):
        ranks = d["pairs"]["filled"][level]["competitors"]["at_critical_step"]
        if {x["id"] for x in ranks[:2]} != {1110, 1115}:
            raise ValueError("expected the opposing pair of skin cells")
        for j, row in enumerate(sorted(ranks[:2], key=lambda r: r["id"])):
            pos = 2 * i + j
            value = 0.001 * row["simultaneous_Pa"]
            left.hlines(pos, 34, value, color=color, lw=1.6)
            left.plot(
                value, pos, marker="o", ms=7, c=color, mfc=color if row == ranks[0] else "white"
            )
            left.text(value + 0.048, pos, f"{value:.3f}", va="center", fontsize=9)
    left.set(xlim=(34, 35.62), ylim=(3.6, -0.6), xlabel="Simultaneous von Mises stress (kPa)")
    left.set_yticks(
        range(4), [f"{t} · {k}" for _, t, _ in levels for k in (1110, 1115)], fontsize=9
    )
    left.set_title("Opposite skins at each filled peak", loc="left")
    delta = d["pairs"]["filled"]["difference"]
    names = ("lift_N", "tip_z_m", "cell_stress_Pa", "front_mean_Pa", "aft_mean_Pa")
    vals = [100 * delta[k]["relative_l2"] for k in names]
    bar = right.barh(np.arange(5), vals, 0.58, color="#456a84")
    right.bar_label(bar, fmt="%.2f%%", fontsize=9, padding=4)
    right.set_yticks(
        range(5), ["Lift", "Tip", "Stress", "Front pressure", "Aft pressure"], fontsize=9
    )
    right.set(xlim=(0, 1.22 * max(vals)), xlabel="Difference relative to 2 µs history (%)")
    right.invert_yaxis()
    right.set_title("Matched times with trapped air", loc="left")
    right.grid(axis="y", visible=False)
    finish(
        fig,
        ax[0, 0],
        "Both runs retain the two viscous chambers. Trapped air adds five acoustic regions. A filled dot marks the leading skin at each peak.",
        dest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("event", "resolution"))
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dict(event=event, resolution=resolution)[args.kind](
        json.loads(args.study.read_text()), args.out
    )


if __name__ == "__main__":
    main()
