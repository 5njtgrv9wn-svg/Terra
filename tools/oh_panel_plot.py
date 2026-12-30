"""Render signed frequency deviations and the computed normal projection at 35 sites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools import figures as fig


def plot(data, out):
    fig.style()
    canvas = fig.plt.figure(figsize=(12.0, 6.3))
    fig._heading(
        canvas,
        "Bending and twist of graphite/epoxy cantilevers",
        "Two symmetric laminates   /   12 plies   /   Dry 3-D modes compared with laser measurements by Oh (1994)",
    )
    panels = data["panels"]
    a = canvas.add_axes([0.077, 0.226, 0.408, 0.534])
    a.set_title("Natural frequency error by experimental row", loc="left")
    a.set(
        xlabel="Row in Table 4.2",
        ylabel="(Computed − observed) / observed   (%)",
        xticks=np.arange(1, 13),
        xlim=(0.4, 12.6),
        ylim=(-0.75, 9.6),
    )
    a.grid(axis="x", visible=False)
    a.axhline(0, color=fig.DARK, lw=0.9)
    for key, label, offset, marker, color in (
        ("quasi", "Quasi-isotropic", -0.13, "o", fig.TEAL),
        ("angle", "±75°", 0.13, "D", fig.BLUE),
    ):
        panel = panels[key]
        rows = [r for r in panel["observations"] if r["status"] == "ordered"]
        coarse = panel["grids"][-2]
        mapped = coarse["from_finest"]["tracked_mode"]
        x = np.array([r["source_row"] for r in rows]) + offset
        y = np.array([r["signed_error_pct"] for r in rows])
        prev = np.array(
            [
                100
                * (
                    coarse["frequencies_Hz"][mapped[r["computed_mode"] - 1] - 1] / r["observed_Hz"]
                    - 1
                )
                for r in rows
            ]
        )
        a.vlines(x, y, prev, lw=1.5, color=color)
        a.scatter(x, prev, color=color, marker="_", s=45, linewidth=1.4)
        a.scatter(x, y, color=color, marker=marker, s=38, label=label, zorder=4)
    a.legend(loc="upper left", ncol=2, borderaxespad=0.45, handletextpad=0.25)
    canvas.text(
        0.077, 0.094, "Vertical marks reach the previous grid. Quasi-isotropic row 10", fontsize=9.4
    )
    canvas.text(
        0.077, 0.061, "was unobserved. Rows 11 and 12 have uncertain shape order.", fontsize=9.4
    )
    canvas.text(0.549, 0.79, "Computed quasi-isotropic modes", weight="bold", fontsize=12.6)
    cmap = fig.colors.LinearSegmentedColormap.from_list("signed", [fig.BLUE, "#f5f6f5", fig.RED])
    panel = panels["quasi"]
    for index, (number, title) in enumerate(((1, "Bending"), (2, "Twist"), (10, "In-plane"))):
        x = 0.549 + index * 0.14
        row = panel["observations"][number - 1]
        z = panel["normalized_w_at_hammer_grid_by_mode"][str(row["computed_mode"])]
        b = canvas.add_axes([x, 0.367, 0.112, 0.297])
        im = b.imshow(np.asarray(z).T, origin="lower", vmin=-1, vmax=1, cmap=cmap, aspect="auto")
        b.set(xticks=[], yticks=[])
        b.set_title(title, fontsize=10.5, pad=8)
        b.spines["bottom"].set(linewidth=3, color=fig.DARK)
        b.spines["right"].set_visible(True)
        b.spines["top"].set_visible(True)
        b.scatter([0], [4], s=41, facecolors="none", edgecolors=fig.DARK, lw=1.35)
        canvas.text(
            x + 0.056,
            0.316,
            f"{row['computed_Hz']:.2f} Hz",
            fontsize=10.5,
            ha="center",
            weight="bold",
        )
        canvas.text(
            x + 0.056, 0.275, f"5Z   {100 * row['laser_5Z_ratio']:.2f}%", fontsize=9.5, ha="center"
        )
    bar = canvas.add_axes([0.549, 0.217, 0.392, 0.018])
    canvas.colorbar(im, cax=bar, orientation="horizontal", ticks=[-1, 0, 1])
    bar.tick_params(labelsize=8.5, length=2.5)
    canvas.text(0.549, 0.112, "Signed normal motion / peak sampled vector amplitude.", fontsize=9.4)
    canvas.text(0.549, 0.078, "Each ring marks the laser site 5Z on the hammer grid.", fontsize=9.4)
    canvas.text(0.549, 0.044, "The clamped edge lies below the bottom row.", fontsize=9.4)
    dest = Path(out)
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig._save(canvas, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot(json.loads(args.record.read_text(encoding="utf-8")), args.out)
