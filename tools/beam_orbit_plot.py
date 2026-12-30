"""Report component work on the same prescribed cantilever path for each wall."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.beam_orbit import SETTLE, setup
from tools.beam_study import WALLS, _close

LABEL = {"roma": "Roma", "sharp": "Sharp", "bao5": "Bao 5"}
KEYS = ("bending_J", "torsion_J", "total_J")


def summarize(study):
    """Use one nominal path and clock family. Separate grid shifts and controls."""
    ref = study["reference"]
    rows = {}
    for record in study["runs"].values():
        s = record["settings"]
        b = s["beam"]
        wall = "sharp" if b.get("wall") == "sharp" else b.get("marker_kernel", "roma")
        level = b["cells_per_chord"]
        if wall not in WALLS or s != setup(ref, wall, level, 0.05):
            raise ValueError("expected standard 0.05 degree orbits on registered grids")
        if (level, wall) in rows:
            raise ValueError("duplicate resolution and wall")
        cycles = record["cycles"]
        periods = [c["period"] for c in cycles]
        if periods != list(range(SETTLE + 1, SETTLE + 1 + s["periods_scored"])):
            raise ValueError("missing or misordered scored period")

        def work(kind, cycles=cycles):
            X = np.array([[c[kind][k] for k in KEYS] for c in cycles]) * 1e6
            _close(X[:, :2].sum(axis=1), X[:, 2], kind + " work", atol=1e-9)
            return X

        force = work("exterior")
        vortex = work("vortex")
        _close(vortex[:, 2], np.zeros(len(cycles)), "neutral work", atol=1e-7)
        _close(vortex, np.tile(vortex[0], (len(cycles), 1)), "steady reference", atol=1e-9)
        _close(work("raw")[:, 2], force[:, 2], "displaced mass work", atol=1e-7)
        for key, fn in [("mean", np.mean), ("min", np.min), ("max", np.max)]:
            _close(record[f"work_{key}_J"], 1e-6 * fn(force[:, 2]), key + " work")
        balances = [c["balance"] for c in cycles]
        eta = np.array([c["work_balance_eta"] for c in balances])
        scale = np.array([c["dry_inertial_scale_J"] for c in balances])
        n = s["steps_per_period"]
        _close(
            force[:, 2] * 1e-6,
            eta * scale * n * np.sin(2 * np.pi / n),
            "damping work",
        )
        rows[level, wall] = dict(
            work=force,
            mean=force.mean(axis=0),
            periods=np.array(periods),
            eta=eta,
            reference=vortex[0],
            mismatch=np.array([c["relative_error_compliance_norm"] for c in cycles]),
            remaining=np.array([c["remaining_relative_load"] for c in balances], float),
        )
    if not rows:
        raise ValueError("no complete records")
    return {k: rows[k] for k in sorted(rows, key=lambda item: (item[0], WALLS.index(item[1])))}


def table(rows):
    lines = [
        "| Wall | Cells/chord | Bending | Torsion | Net | Net range | η | Force difference |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (n, wall), row in rows.items():
        bending, torsion, total = row["mean"]
        net = row["work"][:, 2]
        lines.append(
            f"| {LABEL[wall]} | {n} | {bending:+.3f} | {torsion:+.3f} | {total:+.3f} "
            f"| {net.min():+.3f} to {net.max():+.3f} | {row['eta'].mean():+.2%} "
            f"| {row['mismatch'].mean():.1%} |"
        )
    return "\n".join(lines)


def render(ref, rows, out):
    from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

    style()
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(12, max(5.5, 3.8 + 0.53 * len(rows))),
        gridspec_kw=dict(width_ratios=[1.14, 1]),
    )
    fig.subplots_adjust(left=0.14, right=0.955, wspace=0.3, top=0.732, bottom=0.217)
    _heading(
        fig,
        "Energy exchanged on the same three-dimensional wing motion",
        f"{ref['speed_m_s']:.3f} m/s    ·    {ref['frequency_Hz']:.3f} Hz    ·    "
        "0.05° tip twist    ·    positive work adds energy to the wing",
    )
    left.set_title("Mean work per cycle", loc="left")
    right.set_title("Net work in each cycle", loc="left")
    y = np.arange(len(rows) + 1)
    tick = ["Vortex 12 × 24"] + [f"{LABEL[w]}   {n}/c" for n, w in rows]
    means = np.vstack([next(iter(rows.values()))["reference"], *[r["mean"] for r in rows.values()]])
    left.axvline(0, color=DARK, linewidth=0.8)
    for k, (name, color) in enumerate([("Bending", BLUE), ("Torsion", TEAL)]):
        left.barh(y + (k - 0.5) * 0.31, means[:, k], height=0.3, color=color, label=name)
    left.scatter(means[:, 2], y, color=RED, s=34, marker="D", label="Net", zorder=4)
    left.set_yticks(y, tick)
    left.set_ylim(y[-1] + 0.65, -0.65)
    left.set_xlabel("Work (μJ)")
    left.legend(ncols=3, loc="lower left", bbox_to_anchor=(-0.03, 0.997), fontsize=8, frameon=False)
    right.axhline(0, color=DARK, linewidth=0.8)
    palette = dict(zip(WALLS, (BLUE, RED, TEAL)))
    for (n, w), r in rows.items():
        right.plot(
            r["periods"],
            r["work"][:, 2],
            color=palette[w],
            marker={"roma": "o", "sharp": "s", "bao5": "^"}[w],
            ls="-" if n == 16 else "--",
            markerfacecolor=palette[w] if n == 16 else "white",
            label=f"{LABEL[w]} {n}/c",
        )
    right.set_xticks(next(iter(rows.values()))["periods"])
    right.set_xlabel("Period since startup")
    right.set_ylabel("Work (μJ)")
    right.margins(x=0.08, y=0.19)
    right.legend(
        fontsize=8, ncols=3, loc="lower left", bbox_to_anchor=(-0.03, 0.997), frameon=False
    )
    for ax in (left, right):
        ax.set_title(ax.get_title(loc="left"), loc="left", y=1.17)
    fig.text(
        0.048,
        0.046,
        "The wing follows a prescribed path. The first three periods allow for startup. "
        "These loads do not measure free growth or decay.",
        color=DARK,
        fontsize=9.1,
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--plot", type=Path)
    p.add_argument("--update", type=Path)
    a = p.parse_args()
    study = json.loads(a.study.read_text())
    rows = summarize(study)
    if a.plot:
        render(study["reference"], rows, a.plot)
    if a.update:
        text = a.update.read_text()
        start, end = "<!-- beam-orbit -->", "<!-- /beam-orbit -->"
        if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
            p.error("expected one beam-orbit table")
        a.update.write_text(
            text[: text.index(start) + len(start)]
            + "\n"
            + table(rows)
            + "\n"
            + text[text.index(end) :]
        )
    else:
        print(table(rows))


if __name__ == "__main__":
    main()
