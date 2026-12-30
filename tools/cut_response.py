"""Replot checked post-gust motion for the uncut wing and two physical cuts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.cut_flight import NAMES


def grouped(study):
    rows = {}
    for r in study["runs"].values():
        key = r["specimen"], r["level"], r["speed_m_s"]
        if key in rows:
            raise ValueError(f"duplicate result for {key}")
        rows[key] = r
    expected = {(s, n, u) for s in NAMES for n in (16, 24) for u in (6, 9)}
    if set(rows) != expected or study["after_s"] != 0.3:
        raise ValueError("need both speeds and both grids for all three specimens from 0.30 s")
    return rows


def render(study, out):
    from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

    specs = [
        ("full", "Solid wing", BLUE, "-"),
        ("harmonic", "A · Vibration", TEAL, "--"),
        ("stress", "B · Stress", RED, ":"),
    ]
    style()
    data = grouped(study)
    fig, axes = plt.subplots(2, 2, figsize=(12.1, 8.9), sharex="row", sharey="row")
    fig.subplots_adjust(left=0.09, right=0.975, top=0.775, bottom=0.115, wspace=0.14, hspace=0.43)
    _heading(
        fig,
        "The wing on its original springs",
        "NACA 0012    /    sharp moving wall    /    release after a two-cycle gust    /    0.30 to 1.00 s",
    )
    for j, level in enumerate((16, 24)):
        a, b = axes[:, j]
        a.set_title(f"{level} cells per chord", loc="left")
        a.axhline(0, ls="--", color=DARK, lw=1)
        a.set_xticks([0, 1], labels=["6 m/s", "9 m/s"])
        a.set_xlim(-0.51, 1.51)
        b.set_title(f"Energy at 9 m/s   ·   {level} cells per chord", loc="left")
        b.set(xlabel="Time (s)", xlim=(0.3, 1.0))
        if j == 0:
            a.set_ylabel("Pitch growth rate (s⁻¹)")
            b.set_ylabel("Mechanical energy (µJ)")
        for i, (name, label, color, ls) in enumerate(specs):
            x = np.arange(2) + 0.18 * (i - 1)
            for z, u in zip(x, (6, 9)):
                fit = data[name, level, u]["fit"]
                rate = fit["windows"]["full"]["pitch"]["growth_per_s"]
                fill = "white" if fit["direction"] == "uncertain" else color
                lower, upper = fit["range_per_s"]
                a.plot([z, z], [lower, upper], color=color, lw=2)
                a.plot([z, z], [lower, upper], ls="none", marker="_", color=color, ms=10)
                a.plot(z, rate, marker="o", mec=color, mfc=fill, mew=1.6, ms=7)
            values = np.asarray(data[name, level, 9]["history"])
            b.plot(values[:, 0], 1e6 * values[:, 4], color=color, ls=ls, label=label, lw=2)
    energy = max(
        max(x[4] for x in row["history"]) for row in data.values() if row["speed_m_s"] == 9
    )
    axes[1, 0].set_ylim(0, 1.08e6 * energy)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="center left", bbox_to_anchor=(0.055, 0.855))
    fig.text(
        0.06,
        0.029,
        "Dots show pitch fits. Bars span estimates across methods and windows. Open dots fail a direction check. Energy is averaged over 10 ms.",
        color="#496579",
        fontsize=9.3,
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    render(json.loads(args.study.read_text()), args.out)


if __name__ == "__main__":
    main()
