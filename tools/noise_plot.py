"""Locate bursts of drag alternation under the same inlet and spatial resolution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.exterior_study import matrix
from tools.free_wing import AFTER
from tools.wing_noise import bursts, inputs

GROUPS = {
    "Stationary wall": (
        "noise-wale-fixed",
        "noise-wale-fixed-quiet",
        "noise-wale-fixed-slow",
        "noise-smag-fixed",
    ),
    "Free support": (
        "wallmix-6-16-roma-wale",
        "noise-wale-quiet",
        "noise-wale-slow",
        "wallmix-6-16-roma",
    ),
}
NAMES = ("WALE", "WALE, no gust", "WALE, half step", "Smagorinsky")


def check(data):
    base = [(k, cfg) for k, cfg, _ in matrix([16], [6], models=["roma", "roma-wale"])]
    cases = dict(list(inputs()) + base)
    if data["after_s"] != AFTER or data["runs"].keys() != cases.keys():
        raise ValueError("expected all eight noise controls")
    for k, r in data["runs"].items():
        if r["settings"] != cases[k] or "failed" in r:
            raise ValueError("expected successful noise control with same inputs")
        dt = 0.5 / r["channels"]["CD"]["nyquist_Hz"]
        sample = r["bursts"]
        i = sample["strongest"]
        blocks = sample["blocks"]
        high = np.array([t["high_rms"] for t in blocks])
        if (
            len(blocks) != 50
            or sample["length"] != len(sample["CD"])
            or np.any(high < 0)
            or not np.isfinite(high).all()
            or not np.isclose(dt * cases[k]["steps"], 1)
            or int(np.argmax(high)) != i
        ):
            raise ValueError("invalid block series")
        for j, item in enumerate(blocks):
            if not (
                np.isclose(item["start_s"], j / 50)
                and np.isclose(item["end_s"], (j + 1) / 50)
                and abs(item["odd_minus_even_half"]) <= item["high_rms"] + 1e-13
                and item["high_rms"] <= item["rms"] + 1e-13
            ):
                raise ValueError("inconsistent block statistics")
        ref = bursts(sample["CD"], dt)
        if not np.allclose(
            np.asarray(sample["time_s"]), ref["time_s"] + i / 50, rtol=0, atol=1e-12
        ):
            raise ValueError("different sampling clock")
        for metric in ("high_rms", "rms", "odd_minus_even_half"):
            if not np.isclose(ref["blocks"][0][metric], blocks[i][metric], rtol=1e-10, atol=1e-14):
                raise ValueError("peak burst does not reproduce")
    return data["runs"]


def table(rows):
    output = [
        "| Wing | Treatment | Mean drag | High RMS | Variance in band | Lag 1 | Peak 20 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, ids in GROUPS.items():
        for label, key in zip(NAMES, ids):
            row = rows[key]
            r = row["channels"]["CD"]
            peak = max(q["high_rms"] for q in row["bursts"]["blocks"])
            output.append(
                f"| {group} | {label} | {r['mean']:.5f} | {r['rms_above_80pct_Nyquist']:.3g} "
                f"| {100 * r['variance_share_above_80pct_Nyquist']:.4g}% "
                f"| {r['lag_one']:+.5f} | {peak:.3g} |"
            )
    return "\n".join(output)


def render(rows, out):
    from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

    style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.9))
    fig.subplots_adjust(left=0.089, right=0.969, top=0.781, bottom=0.14, wspace=0.22, hspace=0.54)
    _heading(
        fig,
        "When does drag alternate from one step to the next?",
        "Roma wall    ·    6 m/s    ·    16 cells per chord    ·    20 ms intervals    ·    50 μs baseline time step",
    )
    for col, (group, ids) in enumerate(GROUPS.items()):
        a, b = axes[:, col]
        a.set_title(group, loc="left")
        for label, key, color, ls in zip(
            NAMES, ids, (RED, "#8651a3", TEAL, BLUE), ("-", "--", "-", "-.")
        ):
            blocks = rows[key]["bursts"]["blocks"]
            t = [0.5 * (q["start_s"] + q["end_s"]) for q in blocks]
            a.semilogy(t, [q["high_rms"] for q in blocks], ls, color=color, label=label, lw=1.6)
        a.axvline(AFTER, color=DARK, alpha=0.6, ls=":", lw=1.0)
        a.set_xlim(0, 1)
        a.set_xlabel("Time (s)")
        if col == 0:
            a.set_ylabel("Drag coefficient RMS in band")
        sample = rows[ids[0]]["bursts"]
        t = 1000 * np.array(sample["time_s"])
        cd = np.asarray(sample["CD"])
        # Take 32 contiguous native steps centred on the largest jump in the strongest block.
        j = int(np.clip(np.argmax(abs(np.diff(cd))) - 15, 0, len(cd) - 32))
        tt = t[j : j + 32]
        v = cd[j : j + 32]
        b.set_title(f"WALE   /   32 steps from {tt[0]:.2f} ms", loc="left")
        b.plot(tt - tt[0], v, "-", color=DARK, lw=1)
        for i, c in enumerate([RED, BLUE]):
            mask = (np.arange(len(v)) + j) % 2 == i
            b.plot(tt[mask] - tt[0], v[mask], "o", markersize=4.4, color=c)
        b.set_xlabel("Time from first sample (ms)")
        if col == 0:
            b.set_ylabel("Drag coefficient")
    axes[0, 1].sharey(axes[0, 0])
    axes[0, 0].relim()
    axes[0, 0].autoscale_view(scalex=False)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.515, 0.854),
        ncols=4,
        frameon=False,
    )
    fig.text(
        0.05,
        0.042,
        "Top band starts at 80% of each sampling limit. Dotted lines mark 0.30 s. "
        "Below, red and blue identify odd and even steps.",
        fontsize=9.4,
        color=DARK,
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--plot", type=Path)
    args = p.parse_args()
    rows = check(json.loads(args.study.read_text()))
    print(table(rows))
    if args.plot:
        render(rows, args.plot)


if __name__ == "__main__":
    main()
