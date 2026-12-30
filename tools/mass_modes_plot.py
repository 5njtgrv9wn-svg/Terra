"""Render the dry shape comparison and common-frequency tip responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools import figures as fig


def plot(data, out):
    fig.style()
    canvas = fig.plt.figure(figsize=(11.6, 6.2))
    fig._heading(
        canvas,
        "How a 3% mass cut shifts wing vibration",
        "Dry linear response to three prescribed load patterns   /   1% first-mode damping on each wing",
    )
    cases = data["cases"]
    a = canvas.add_axes([0.112, 0.224, 0.312, 0.584])
    a.grid(False)
    a.spines["bottom"].set_visible(False)
    a.spines["left"].set_visible(False)
    a.set_title("Modal assurance criterion on the shell", loc="left")
    z = np.asarray(cases["mass"]["from_uncut"]["leading_mac"])
    cmap = fig.colors.LinearSegmentedColormap.from_list(
        "overlap", ["#edf3f5", "#9acfcf", "#006563"]
    )
    a.imshow(z, vmin=0, vmax=1, cmap=cmap)
    for (i, j), value in np.ndenumerate(z):
        if value >= 0.01:
            a.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.62 else fig.DARK,
                weight="bold" if value > 0.6 else "normal",
            )
    a.set_xticks(np.arange(6))
    a.set_yticks(np.arange(6))
    a.set_xticklabels(
        [f"{i + 1}\n{hz:.0f}" for i, hz in enumerate(cases["mass"]["frequencies_Hz"][:6])],
        fontsize=9.0,
    )
    a.set_yticklabels(
        [f"{i + 1}    {hz:.0f}" for i, hz in enumerate(cases["uncut"]["frequencies_Hz"][:6])],
        fontsize=9.5,
    )
    a.set_xticks(np.arange(0.5, 5.6), minor=True)
    a.set_yticks(np.arange(0.5, 5.6), minor=True)
    a.grid(True, which="minor", color="white", lw=1.5)
    a.tick_params(which="both", length=0, pad=6)
    a.set_xlabel("97% mass limit   /   rank and frequency (Hz)", labelpad=8)
    a.set_ylabel("Uncut   /   rank and frequency (Hz)", labelpad=9)

    b = canvas.add_axes([0.561, 0.224, 0.393, 0.584])
    b.set_title("Quarter-chord tip motion at fixed drive rates", loc="left")
    b.set_xscale("log")
    b.set_xlim(0.26, 49)
    b.set_ylim(-0.45, 2.78)
    b.set_xticks([0.3, 1, 3, 10, 30])
    b.set_xticklabels(["0.3", "1", "3", "10", "30"])
    b.minorticks_off()
    b.grid(False, axis="y")
    b.set_xlabel("RMS of three peak amplitudes (µm, log scale)", labelpad=11)
    b.set_yticks([2, 1, 0])
    runs = ["gust_rate", "cut_probe", "uncut_first"]
    b.set_yticklabels([f"{cases['uncut'][r]['frequency_Hz']:.3f} Hz" for r in runs], fontsize=9.8)
    b.tick_params(axis="y", which="both", length=0, pad=8)
    b.spines["left"].set_visible(False)
    for y in (0.5, 1.5, 2.5):
        b.axhline(y, color=fig.PALE, lw=1.1)
    for name, label, offset, color, marker in (
        ("uncut", "Uncut", 0.203, fig.BLUE, "o"),
        ("mass", "97% mass", 0, fig.TEAL, "s"),
        ("volume", "68% volume", -0.203, fig.RED, "D"),
    ):
        values = [cases[name][r]["rms_of_tip_amplitudes_m"] * 1.0e6 for r in runs]
        levels = np.arange(2, -1, -1) + offset
        b.scatter(values, levels, s=40, marker=marker, c=color, label=label, zorder=3)
        for x, y in zip(values, levels):
            b.annotate(
                f"{x:.4f}" if x < 1 else f"{x:.3f}",
                (x, y),
                xytext=(7, 0),
                textcoords="offset points",
                color=color,
                fontsize=9.8,
                weight="bold",
                va="center",
            )
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.013),
        ncol=3,
        handletextpad=0.25,
        columnspacing=1.4,
    )
    canvas.text(
        0.06,
        0.045,
        "Blank cells have MAC below 0.01. Each frequency uses the same three force vectors on all wings. No flow is recomputed.",
        fontsize=9.6,
        color="#496579",
    )
    fig._save(canvas, Path(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plot(json.loads(args.record.read_text()), args.out)


if __name__ == "__main__":
    main()
