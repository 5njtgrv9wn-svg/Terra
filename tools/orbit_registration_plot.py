"""Replot vertical grid offsets with independent checks on work and lift symmetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.beam_orbit import SETTLE
from tools.beam_orbit_plot import KEYS, LABEL
from tools.beam_study import WALLS, _close
from tools.orbit_registration import registration, table

PARTS = ("mean", "fundamental", "higher", "variable")


def verify(data):
    runs, rows, checks = (data[k] for k in ("runs", "registrations", "reflection"))
    if not rows or runs.keys() != rows.keys():
        raise ValueError("missing registered orbits")
    ix = {}
    levels = set()
    works = {}
    for name, row in rows.items():
        rec = runs[name]
        level, wall, dz = registration(rec["settings"], data["reference"])
        if rec["settings"]["steps_per_period"] % 2:
            raise ValueError("need an even number of steps to match reflected phases")
        if (level, wall, dz) != (row["level"], row["wall"], row["offset_dx"]) or (wall, dz) in ix:
            raise ValueError("wrong or repeated registration")
        ix[wall, dz] = name
        levels.add(level)
        cycles = rec["cycles"]
        if [v["period"] for v in cycles] != list(
            range(SETTLE + 1, SETTLE + 1 + rec["settings"]["periods_scored"])
        ):
            raise ValueError("missing or misordered periods")
        work = np.array([[v["exterior"][k] for k in KEYS] for v in cycles])
        _close(work[:, 0] + work[:, 1], work[:, 2], "net work")
        _close(work.mean(axis=0), [row["mean_work_J"][k] for k in KEYS], "mean work")
        _close(
            np.mean([v["exterior_nonharmonic_fraction"] for v in cycles]),
            row["mean_nonharmonic"],
            "nonharmonic load",
        )
        for field, key in (("mean", "mean_CL"), ("rms", "std_CL")):
            _close(rec["channels"]["CL"][field], row[key], key)
        works[name] = work
    if len(levels) != 1 or any((wall, 0) not in ix for wall, _ in ix):
        raise ValueError("use one resolution with a centred control per wall")
    pairs = {
        name: ix[wall, -dz] for (wall, dz), name in ix.items() if dz >= 0 and (wall, -dz) in ix
    }
    if pairs.keys() != checks.keys():
        raise ValueError("incomplete reflection checks")
    for (wall, _), name in ix.items():
        _close(
            (works[name] - works[ix[wall, 0]]).mean(axis=0),
            [rows[name]["change_from_center_J"][k] for k in KEYS],
            "change from centre",
        )
        if name not in pairs:
            continue
        test = checks[name]
        other = pairs[name]
        if test["partner"] != other:
            raise ValueError("wrong reflection partner")
        for key, sign in (("CL", -1), ("CD", 1)):
            a = runs[name]["channels"][key]
            b = runs[other]["channels"][key]
            r = test["signals"][key]
            _close(a["mean"] - sign * b["mean"], r["mean_difference"], "signed mean")
            _close(abs(r["mean_difference"]), r["rms_components"]["mean"], "mean RMS")
            comp = np.array([r["rms_components"][k] for k in PARTS])
            if (comp < 0).any() or len(r["by_period_rms"]) != len(works[name]):
                raise ValueError("invalid RMS decomposition")
            _close(np.linalg.norm(comp), r["rms_difference"], "orthogonal components")
            _close(
                np.linalg.norm(r["by_period_rms"]) / np.sqrt(len(works[name])),
                r["rms_difference"],
                "period RMS",
            )
            scale = np.hypot(a["rms"], b["rms"]) / np.sqrt(2)
            if scale:
                _close(
                    r["rms_difference"] / scale,
                    r["rms_over_fluctuation"],
                    "relative reflection error",
                )
            elif r["rms_over_fluctuation"] is not None:
                raise ValueError("undefined relative reflection error")
    return {
        ix[p]: works[ix[p]][:, 2] * 1e6 for p in sorted(ix, key=lambda v: (WALLS.index(v[0]), v[1]))
    }


def label(row):
    return f"{LABEL[row['wall']]}    {row['offset_dx']:+.2f}".replace("+0.00", "  0.00").replace(
        "-", "−"
    )


def symmetry_table(data):
    lines = [
        "| Wall and offset | Lift RMS difference | Relative to lift variation | Repeating higher harmonics | Between cycles | Drag RMS difference |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in verify(data):
        if name not in data["reflection"]:
            continue
        s = data["reflection"][name]["signals"]
        c = s["CL"]
        rel = c["rms_over_fluctuation"]
        diff = c["rms_difference"]
        value = f"{rel:.4%}" if rel is not None else "—"
        a, b = [f"{(c['rms_components'][k] / diff) ** 2:.2%}" if diff else "—" for k in PARTS[2:]]
        lines.append(
            f"| {label(data['registrations'][name])} | {diff:.4g} | {value} | {a} | {b} | {s['CD']['rms_difference']:.4g} |"
        )
    return "\n".join(lines)


def render(data, out):
    from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

    rows = data["registrations"]
    work = verify(data)
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, max(5.4, 3.4 + 0.48 * len(rows))), sharey=True)
    fig.subplots_adjust(left=0.165, bottom=0.184, right=0.958, top=0.743, wspace=0.155)
    level = next(iter(rows.values()))["level"]
    _heading(
        fig,
        "What changes when the grid moves past the wing?",
        f"{level} cells per chord    ·    offsets in cells along z    ·    same imposed motion and physical clock",
    )
    a.set_title("Net work delivered to the wing", loc="left")
    b.set_title("Lift at zero incidence and in motion", loc="left")
    colors = dict(roma=BLUE, sharp=TEAL, bao5=RED)
    for i, (name, x) in enumerate(work.items()):
        row = rows[name]
        color = colors[row["wall"]]
        a.hlines(i, min(x), max(x), color=color, lw=1.3)
        a.scatter(
            x,
            [i] * len(x),
            s=24,
            facecolor="white",
            edgecolor=color,
            zorder=3,
            label="Single cycle" if i == 0 else None,
        )
        a.scatter(
            x.mean(),
            i,
            s=53,
            marker="D",
            color=color,
            zorder=4,
            label="Four-cycle mean" if i == 0 else None,
        )
        start, end = row["stationary_mean_CL"], row["mean_CL"]
        b.plot([start, end], [i, i], color=color, lw=1.3)
        b.scatter(
            start,
            i,
            s=72,
            facecolor="white",
            edgecolor=color,
            zorder=3,
            label="Fixed wing" if i == 0 else None,
        )
        b.scatter(
            end,
            i,
            s=27,
            color=color,
            marker="s",
            zorder=4,
            label="Prescribed motion" if i == 0 else None,
        )
    a.set_yticks(np.arange(len(work)), [label(rows[n]) for n in work])
    a.set_ylim(len(work) - 0.4, -0.6)
    for tick, name in zip(a.get_yticklabels(), work):
        tick.set_color(colors[rows[name]["wall"]])
    a.set_xlabel("Work per cycle (µJ)")
    b.set_xlabel("Mean lift coefficient")
    b.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useMathText=True)
    for ax in (a, b):
        ax.axvline(0, color=DARK, lw=0.9, zorder=0)
        ax.margins(x=0.10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.49, -0.15), ncol=2)
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    data = json.loads(a.study.read_text())
    print(table(data), symmetry_table(data), sep="\n\n")
    if a.plot:
        render(data, a.plot)


if __name__ == "__main__":
    main()
