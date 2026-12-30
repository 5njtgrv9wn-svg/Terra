"""Reproduce two-way versus stationary-load vibration comparisons from compact data."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from matplotlib.ticker import NullFormatter

from tools.figures import BLUE, DARK, GOLD, TEAL, _heading, _save, plt, style

SERIES = (
    ("two_way", "Moving wall", TEAL, "o"),
    ("dry", "Fixed loads, dry mass", BLUE, "s"),
    ("effective", "Fixed loads, adjusted inertia", GOLD, "^"),
)


def _stats(row, model):
    if model == "two_way":
        return row["two_way"]["std"], row["two_way_half_rms_m"]
    r = row["passive"][model]
    return r["late"]["std"], r["half_rms_m"]


def render(study, dest):
    rows = study["results"]
    if any(not re.fullmatch(r"(diffuse|sharp)-[1-9][0-9]*", k) for k in rows):
        raise ValueError("use the base paired grid levels without variants")
    grouped = {
        wall: {int(k.split("-")[1]): r for k, r in rows.items() if k.startswith(wall + "-")}
        for wall in ("diffuse", "sharp")
    }
    levels = sorted(grouped["diffuse"])
    if not levels or levels != sorted(grouped["sharp"]):
        raise ValueError("need both wall treatments at matching grid levels")
    for k, row in rows.items():
        trace = row["trace"]
        t = np.asarray(trace["time_s"])
        if not (
            len(t) > 1
            and np.all(np.diff(t) > 0)
            and 0.32 < t[0] <= 0.321
            and np.isclose(t[-1], 0.64)
        ):
            raise ValueError(f"{k} needs a matched late 0.32–0.64 s record")
    style()
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), gridspec_kw={"width_ratios": [1.48, 1]})
    fig.subplots_adjust(left=0.103, right=0.963, bottom=0.135, top=0.765, wspace=0.255, hspace=0.53)
    _heading(
        fig,
        "How much does wall motion change the vibration?",
        "Steady inflow at 14° incidence   /   NACA 0012   /   7.5 m/s   /   Reynolds number 40,000",
    )
    handles = []
    n = levels[-1]
    for j, (wall, out) in enumerate(grouped.items()):
        wave, energy = axes[j]
        label = "Diffuse markers" if wall == "diffuse" else "Sharp links"
        wave.set_title(f"{label}   ·   {n} cells per chord", loc="left")
        energy.set_title(f"{label}   ·   vibration level", loc="left")
        trace = out[n]["trace"]
        t = np.array(trace["time_s"])
        wave.axhline(0, c="#acbec5", lw=0.78)
        wave.axvline(0.48, c="#acbec5", lw=1.0, ls="--")
        series = SERIES[: 3 - j]
        for i, (name, description, color, marker) in enumerate(series):
            mean = out[n]["two_way"]["mean"] if not i else out[n]["passive"][name]["late"]["mean"]
            values = (np.asarray(trace[name + "_m"]) - mean) * 1e6
            line = wave.plot(
                t,
                values,
                color=color,
                lw=1.45 if i == 0 else 1.24,
                label=description,
                ls=["-", "-", "--"][i],
                zorder=4 - i,
            )[0]
            if not j:
                handles.append(line)
            for k, level in enumerate(levels):
                rms, halves = _stats(out[level], name)
                x = k + (i - (len(series) - 1) / 2) * 0.2
                ys = np.asarray([rms, *halves]) * 1e6
                if not np.isfinite(ys).all() or ys.min() <= 0:
                    raise ValueError("expected finite nonzero vibration levels")
                energy.plot([x, x], ys[1:], lw=2, c=color)
                energy.scatter([x, x], ys[1:], color=color, marker="_", s=45)
                energy.scatter(
                    x,
                    ys[0],
                    marker=marker,
                    s=52,
                    color=color,
                    edgecolor="white",
                    linewidth=0.75,
                    zorder=3,
                )
        wave.set(
            xlim=(0.32, 0.64),
            xticks=np.arange(0.32, 0.65, 0.08),
            xlabel="Time (s)",
            ylabel="Tip relative to late mean (µm)",
        )
        energy.set_yscale("log")
        energy.set_xticks(np.arange(len(levels)), list(map(str, levels)))
        energy.set(
            xlabel="Cells per chord", ylabel="RMS about mean (µm)", xlim=(-0.5, len(levels) - 0.5)
        )
        energy.margins(y=0.13)
        lo, hi = energy.get_ylim()
        ticks = [m * 10.0**p for p in range(-5, 5) for m in (1, 2, 5)]
        tickset = [x for x in ticks if lo <= x <= hi]
        if len(tickset) >= 2:
            energy.set_yticks(tickset, [f"{x:g}" for x in tickset])
            energy.yaxis.set_minor_formatter(NullFormatter())
        energy.grid(axis="x", visible=False)
    fig.legend(
        handles=handles, loc="center left", bbox_to_anchor=(0.05, 0.845), ncol=3, handlelength=3
    )
    fig.text(
        0.062,
        0.032,
        "Symbols show 0.32–0.64 s. Bars connect the two half-window values. Each trace uses its own mean. "
        "Vertical scales differ between walls.",
        color=DARK,
        fontsize=9.35,
    )
    _save(fig, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    render(json.loads(args.file.read_text()), args.out)


if __name__ == "__main__":
    main()
