"""Plot the recorded cut and matched support controls without rerunning the solvers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from tools.figures import BLUE, DARK, GOLD, RED, TEAL, _heading, _save, plt, style


def render(data, out):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4))
    fig.subplots_adjust(left=0.10, right=0.95, top=0.81, bottom=0.095, wspace=0.28, hspace=0.64)
    n = data["rows"]["old"]["design_loads"]
    _heading(
        fig,
        "Protecting the trailing edge under startup loads",
        f"Three independent flows   /   76% envelope volume cap   /   same {n} design loads after the inlet ramp",
    )
    old, best = data["rows"]["old"], data["rows"][data["selected"]]
    trace = data["unsupported"]
    if trace is None:
        raise ValueError("supply the rejected trajectory to draw this figure")
    chamber = np.asarray(data["chamber"])
    palette = ["#f0f4f7", "#d6e3ec", "#b0cedd", "#689fbc", BLUE]
    for ax, row, name in zip(
        axes[0], [old, best], ["Outer skin and chamber walls", "Two extra spars and one rib"]
    ):
        counts = np.asarray(row["layers"])
        nx, ny = counts.shape
        ax.grid(False)
        ax.set_title(f"{name}   ·   {1e3 * row['mass_kg']:.4f} g", loc="left")
        for i, j in np.ndindex(counts.shape):
            face = TEAL if chamber[i, j] else palette[int(counts[i, j]) - 2]
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=face, edgecolor="white", lw=0.72))
        ax.set(xlim=(0, ny), ylim=(nx, 0), xlabel="Span cell, root to tip", ylabel="Chord cell")
        ax.set_xticks(np.arange(0.5, ny), range(ny))
        ax.set_yticks(np.arange(0.5, nx), range(nx))
        ax.tick_params(axis="both", length=0, labelsize=9)
        i, j, _ = old["static"]["minimum"]["lower_ijk"]
        ax.plot(j, i, "o", color=RED, ms=8, markeredgecolor="white", markeredgewidth=1.2)
    for x, color, desc in [
        (0.116, palette[0], "Only two skins"),
        (0.31, BLUE, "All six layers"),
        (0.495, TEAL, "Gas chamber"),
        (0.68, RED, "Node of first closure"),
    ]:
        fig.add_artist(
            Rectangle(
                (x, 0.455), 0.014, 0.015, transform=fig.transFigure, fc=color, ec="#aac0ca", lw=0.6
            )
        )
        fig.text(x + 0.022, 0.462, desc, va="center", fontsize=9.8)

    time, gap, _ = np.asarray(trace["trace"]).T
    ax, ab = axes[1]
    ax.set_title("Clearance during startup", loc="left")
    ax.axhline(0, c=DARK, lw=0.9)
    ax.plot(time * 1e3, gap, c=RED, lw=2.2, label="First cut, coupled")
    ax.scatter(time[-1] * 1e3, gap[-1], c=RED, zorder=4, s=28)
    for row, col, name in [(old, GOLD, "First cut"), (best, TEAL, "Braced")]:
        sampled = np.asarray(row["sampled_minimum"])
        ax.plot(
            sampled[:, 0] * 1e3,
            sampled[:, 1],
            "o--",
            c=col,
            ms=4,
            label=f"{name}, static",
        )
    ax.set(xlim=(0, 12), ylim=(-0.235, 1.10), xlabel="Time (ms)", ylabel="Fraction of gap at rest")
    ax.legend(loc="lower left", handlelength=1.5, frameon=True, framealpha=1, edgecolor="none")
    ax.annotate(
        f"Stopped at {time[-1] * 1e3:.3f} ms",
        xy=(time[-1] * 1e3, gap[-1]),
        xytext=(7.3, 0.37),
        fontsize=9.2,
        arrowprops=dict(arrowstyle="->", color=DARK),
    )
    ab.set_title("Clearance and compliance of ten layouts", loc="left")
    ab.axhspan(data["minimum_ratio"], 1.05, color=TEAL, alpha=0.12)
    ab.axhline(data["minimum_ratio"], c=TEAL, lw=0.9)
    ab.axhline(0, c=DARK, lw=0.9)
    for row in data["rows"].values():
        x = row["compliance_J"] * 1e6
        y = min(row[k]["minimum"]["ratio"] for k in ("uniform", "static"))
        label = "Chosen" if row is best else "First cut" if row is old else None
        col = TEAL if row is best else RED if row is old else BLUE
        ab.scatter(x, y, c=col, s=64 if label else 32, zorder=3, edgecolors="white", lw=0.65)
        if label:
            ab.annotate(
                label,
                (x, y),
                xytext=(-36, -24) if row is best else (8, -4),
                textcoords="offset points",
                color=col,
                weight="bold",
                fontsize=9.5,
            )
    ab.set(
        xlabel="Mean compliance at fixed post-ramp loads (µJ)",
        ylabel="Lower static gap ratio",
        ylim=(-0.34, 1.05),
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    render(json.loads(a.data.read_text()), a.out)


if __name__ == "__main__":
    main()
