"""Replot the matched field transfer study, without flow histories."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from tools.figures import BLUE, DARK, RED, _heading, _save, plt, style
from tools.marker_study import KERNELS, LEVELS, SPEEDS


def plot(data, dest):
    def row(n, u, kernel):
        return data["groups"][f"{n}-{u}"]["kernels"][kernel]

    style()
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.5))
    fig.subplots_adjust(hspace=0.76, wspace=0.32, left=0.088, right=0.97, top=0.764, bottom=0.095)
    _heading(
        fig,
        "Lift from a grid shift on a stationary wing section",
        "Symmetric NACA 0012 at zero incidence    /    mean forces over the last six chord transits",
    )
    handles = [
        Line2D([], [], color=BLUE, lw=2.5, label="Roma, three sites"),
        Line2D([], [], color=RED, lw=2.5, label="Bao, five sites"),
        Line2D([], [], color=DARK, marker="o", label="6 m/s"),
        Line2D([], [], color=DARK, marker="D", ls="--", label="9 m/s"),
    ]
    fig.legend(handles=handles, ncol=4, loc="center right", bbox_to_anchor=(0.97, 0.848))
    for ax, n in zip(axs[0], LEVELS):
        ax.set_title(f"{n} cells per chord", fontsize=11.5)
        ax.axhline(0, lw=0.8, color="#87a4b4")
        ax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5], ["−½", "−¼", "0", "¼", "½"])
        ax.set_xlim(-0.54, 0.54)
        ax.set_xlabel("Body height change (cells)")
        ax.set_ylim(-26, 26)
    axs[0, 0].set_ylabel("Mean lift coefficient × 1,000")
    stats = ["rms_CL", "rms_CM_ea", "mean_CD"]
    labels = [
        "Lift bias across positions",
        "Moment bias about 40% chord",
        "Mean drag across positions",
    ]
    units = [
        "RMS of mean lift coefficient",
        "RMS of mean moment coefficient",
        "Mean drag coefficient",
    ]
    for ax, key, title, unit in zip(axs[1], stats, labels, units):
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(unit)
        ax.set_xlabel("Cells per chord")
        ax.set_xticks(LEVELS)
        ax.set_xlim(15, 33)
        if key.startswith("rms"):
            ax.set_yscale("log")
            ax.grid(which="minor", alpha=0.48)
    for rule, color in zip(KERNELS, [BLUE, RED]):
        for u, marker, ls in zip(SPEEDS, ["o", "D"], ["-", "--"]):
            style_line = dict(
                color=color,
                marker=marker,
                ls=ls,
                mfc="white" if u == 6 else color,
                ms=5.5 if u == 6 else 3.3,
                lw=1.6 if u == 6 else 1.0,
                mew=1.2,
            )
            for n, ax in zip(LEVELS, axs[0]):
                phase = row(n, u, rule)["phases"]
                d = np.arange(-500, 501, 125)
                lift = np.array([phase[str(i)]["mean"][0] for i in d])
                if not np.isclose(np.sqrt(np.mean(lift[:-1] ** 2)), row(n, u, rule)["rms_CL"]):
                    raise ValueError("phase samples disagree with the archived RMS")
                ax.plot(d / 1000, 1000 * lift, **style_line)
            for key, ax in zip(stats, axs[1]):
                ax.plot(LEVELS, [row(n, u, rule)[key] for n in LEVELS], **style_line)
    _save(fig, dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plot(json.loads(args.report.read_text()), args.out)
