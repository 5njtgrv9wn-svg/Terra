"""Show whole-record and late stress together with motion for each cut."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

SHAPES = {
    "solid": "Solid wing",
    "harmonic": "First vibration cut",
    "harmonic-final": "Third vibration cut",
    "compliance": "Compliance cut",
    "stress": "Reinforced cut",
}


def chart(data, level, out):
    rows = data["runs"]
    style()

    def entry(tag, mode="full"):
        return rows[f"{tag}-n{level}-{mode}"]

    for name in SHAPES:
        for m in ("m10", "m32", "full"):
            row = entry(name, m)
            if (
                row["cells_per_chord"] != level
                or row["modes"] != {"m10": 10, "m32": 32, "full": 0}[m]
            ):
                raise ValueError("inconsistent grid or basis")
    fig, axes = plt.subplots(
        1, 3, figsize=(13.25, 6.8), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.48])
    )
    fig.subplots_adjust(left=0.162, right=0.972, bottom=0.226, top=0.757, wspace=0.165)
    _heading(
        fig,
        "Moving the internal supports changes peak stress at equal mass",
        f"Clamped NACA 0012   /   sharp wall   /   {level} fluid cells per chord   /   37.5 Hz gust   /   stresses at 81 stored times",
    )
    mass, tip, stress = axes
    y = np.arange(len(SHAPES))
    for i, (ax, title, label) in enumerate(
        zip(
            axes,
            ["Mass", "Tip amplitude", "Largest sampled von Mises stress"],
            ["Mass  (g)", "37.5 Hz response  (mm)", "Stress  (kPa)"],
        )
    ):
        ax.set_title(title, loc="left", fontsize=11.3)
        ax.set_xlabel(label)
        ax.yaxis.grid(False)
        ax.set_yticks(y)
        ax.set_yticklabels(list(SHAPES.values()) if i == 0 else [])
        ax.set_ylim(len(y) - 0.46, -0.56)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=12)
        for k in y[1::2]:
            ax.axhspan(k - 0.45, k + 0.45, facecolor="#f5f8f9", zorder=-2)
    mass.set_xlim(0, 3.28)
    tips = [entry(name)["tip_m"] * 1000 for name in SHAPES]
    tip.set_xlim(0, max(tips) * 1.36)
    for j, name in enumerate(SHAPES):
        a = entry(name)
        col = TEAL if name == "stress" else DARK if name == "solid" else BLUE
        for ax, v, fmt in [(mass, a["mass_kg"] * 1e3, ".3f"), (tip, tips[j], ".3f")]:
            ax.barh(j, v, height=0.33, color=col)
            ax.annotate(
                format(v, fmt),
                (v, j),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
                color=col,
                fontweight="bold",
            )
        peaks = [entry(name, m)["peak_stress_Pa"] * 0.001 for m in ("m10", "m32", "full")]
        late = a["late"]["peak_stress_Pa"] * 0.001
        stress.hlines(j, min(peaks + [late]), max(peaks + [late]), lw=1.4, color="#8aa4b4")
        for k, (x, offset, c, shape, text) in enumerate(
            [
                (peaks[0], -0.155, BLUE, "^", "10 modes"),
                (peaks[1], 0.155, BLUE, "v", "32 modes"),
                (peaks[2], 0.0, RED, "o", "Full solve"),
                (late, 0.0, TEAL, "|", "Full, late interval"),
            ]
        ):
            stress.plot(
                x,
                j + offset,
                color=c,
                marker=shape,
                markersize=12 if k == 3 else 6.6,
                markeredgewidth=2 if k == 3 else 0.9,
                linestyle="none",
                markerfacecolor="white" if k < 2 else c,
                label=text if j == 0 else None,
            )
        stress.annotate(
            f"{peaks[2]:.1f}",
            (max(peaks), j),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color=RED,
            fontweight="bold",
        )
    stress.set_xlim(0, 1.23 * max(entry(k)["peak_stress_Pa"] * 0.001 for k in SHAPES))
    stress.legend(
        ncol=4,
        bbox_to_anchor=(0.5, 0.102),
        loc="center",
        bbox_transform=fig.transFigure,
        columnspacing=2.1,
        fontsize=10.3,
        handletextpad=0.34,
    )
    count = sum(
        entry(k, m).get("recovery", {}).get("retries", 0)
        for k in SHAPES
        for m in ("m10", "m32", "full")
    )
    fig.text(
        0.5,
        0.043,
        f"Bars use full structural solves. Late stress covers the last six gust cycles. "
        f"The 15 trajectories include {count} accepted wall-event retries.",
        ha="center",
        color="#496579",
        fontsize=10,
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--level", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    chart(json.loads(args.data.read_text()), args.level, args.out)


if __name__ == "__main__":
    main()
