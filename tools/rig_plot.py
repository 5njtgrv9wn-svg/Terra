"""Visualize the pitch–plunge controls from tools.rig_report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style
from tools.sodja import MEASURED


def plot(study, dest):
    cases = study["cases"]
    style()
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.4))
    fig.subplots_adjust(left=0.089, right=0.965, bottom=0.095, top=0.79, wspace=0.245, hspace=0.59)
    _heading(
        fig,
        "A change of sign alone does not identify the flutter mode",
        "NACA 0012 tunnel rigs   /   one spanwise plane   /   sharp wall   /   post-pulse fits from 0.30 to 1.80 s",
    )
    frequency, phase, rate, adjacent = axs.flat
    colors = [BLUE, TEAL, RED]
    for ax in (frequency, phase, rate):
        ax.set_xlabel("Fluid cells per chord")
    frequency.set_title("Dominant joint pitch and plunge", loc="left")
    phase.set_title("Pitch phase relative to heave", loc="left")
    rate.set_title("Growth at the experimental onset speed", loc="left")
    adjacent.set_title("Gjerek rig near the observed onset", loc="left")
    rate.axhline(0, ls="--", lw=1, color=DARK)
    adjacent.axhline(0, ls="--", lw=1, color=DARK)
    adjacent.axvline(9.0, ls=":", lw=1, color=DARK)
    ticks = set()
    for config, mark, color, desc in zip(
        MEASURED, ["o", "s", "^"], colors, ["Sodja 1", "Sodja 2", "Gjerek"]
    ):
        target = MEASURED[config]
        u = target["speed_m_s"]
        size = []
        freq = []
        angles = []
        growth = []
        for n in [16, 32, 64, 96, 128]:
            r = cases.get(f"link-sodja{config}-s{u:g}-{n}")
            if r is None:
                continue
            fit = r["assessment"]
            q = fit["reported"]
            if q is None:
                continue
            size.append(n)
            ticks.add(n)
            angles.append(q["phase_deg"])
            freq.append(q["frequency_Hz"])
            growth.append(q["growth_per_s"])
            # Bands are variation over six fits, not confidence intervals.
            rate.vlines(n, *fit["rate_range_per_s"], color=color, alpha=0.36, lw=4)
        if not size:
            continue
        for ax, y in [(frequency, freq), (phase, angles), (rate, growth)]:
            ax.plot(
                size,
                y,
                color=color,
                marker=mark,
                markersize=6,
                ls="none" if ax is phase else "-",
                label=desc,
            )
        if config != "gjerek":
            for ax, key in [(frequency, "frequency_Hz"), (phase, "phase_deg")]:
                ax.axhline(target[key], color=color, ls="--", lw=1)
    for ax in (frequency, phase, rate):
        ax.set_xticks(sorted(ticks))
    for n, c, m in zip(
        [16, 32, 64, 96, 128], colors + ["#b78012", "#805995"], ["o", "s", "^", "v", "d"]
    ):
        pairs = []
        for u in [8.6, 9.0, 9.6]:
            r = cases.get(f"link-sodjagjerek-s{u:g}-{n}")
            if r and r["assessment"]["reported"]:
                pairs.append((u, r["assessment"]["reported"]["growth_per_s"]))
        if pairs:
            adjacent.plot(*zip(*pairs), marker=m, color=c, label=f"{n} cells")
    frequency.set_ylabel("Frequency  (Hz)")
    phase.set(ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180], ylabel="Phase  (°)")
    for ax in [rate, adjacent]:
        ax.set_ylabel("Rate  (s⁻¹)")
    adjacent.set(xlabel="Stream speed  (m/s)", xticks=[8.6, 9.0, 9.6])
    adjacent.legend(loc="best", ncol=2)
    phase.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.66),
        ncol=3,
        frameon=True,
        framealpha=1,
        edgecolor="none",
    )
    fig.text(
        0.089,
        0.843,
        "Dashed color lines show the Sodja experiments. Vertical bars show the range over both fit intervals and three model orders.",
        fontsize=9.8,
        color="#496579",
    )
    _save(fig, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.study.read_text()), args.out)


if __name__ == "__main__":
    main()
