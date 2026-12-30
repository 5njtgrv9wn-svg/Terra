"""Join the 90% cantilever grid and clock studies without refitting their display traces."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from tools import beam_clock, beam_grid
from tools.beam_explorer import checked_trace
from tools.beam_study import STARTS, _close

STUDIES = Path(__file__).resolve().parents[1] / "docs" / "studies"
CODES = {"U16": "u16-16", "U16-24": "u16-24", "U24": "u24-24", "B16": "b16-16", "B24": "b24-24"}
WINDOWS = [(0.0, 0.25), (0.25, 0.8), (0.8, 1.5)]
NOMINAL = (0.55, 1.5, 6)


def _row(label, data, modes):
    code = CODES[label]
    name, pilot, case = beam_clock.inputs(code)
    run = data["runs"][code if label == "U16-24" else name]
    ref = modes["inputs"][label]
    if (
        data["source"] != modes["shared_build"]
        or (
            "fine_box" in case
            and data["drivers"].get("refined_les.py") != modes["refinement_sha256"]
        )
        or run["case"] != case
        or run["pilot"]["steps"] != pilot["steps"]
        or run.get("name", name) != name
        or ref["folder"] != name
        or ref["status"] != "complete"
        or beam_clock.dt(case) != run["dt_s"]
        or run["dt_s"] != ref["dt_s"]
        or any(
            run["sha256"][k] != ref["sha256"][k]
            for k in (
                "history.csv",
                "coordinates.npz",
                "case.json",
                "metadata.json",
                "summary.json",
                "status.json",
            )
        )
    ):
        raise ValueError(f"{label} uses a different release or build")
    checked_trace(run)
    _close(run["dry_Hz"], modes["dry_Hz"], "dry frequencies")
    checks = run["checks"]
    _close([c["start_s"] for c in checks["checks"]], STARTS, "window starts")
    errors = [c["tip_fit"]["relative_fit_error"] for c in checks["checks"]]
    screen = ref["combined_screen"]
    _close(errors, screen["fit_residuals"]["tip_z_m"], "tip fit residuals")
    if any(checks[k] != screen[k] for k in ("issues", "direction")):
        raise ValueError(f"{label} has inconsistent screens")

    rates = {}
    for fit in modes["sweeps"]:
        key = fit["requested_start_s"], fit["requested_end_s"], fit["rank"]
        if key in rates or fit["nominal"] != (key == NOMINAL):
            raise ValueError("duplicate or mislabeled fit")
        station = fit["stations"][label]
        index = station["match"]["index"]
        if not 0 <= index < len(station["poles"]):
            raise ValueError("missing selected pole")
        rates[key] = station["poles"][index]["growth_per_s"]
    choices = set(product(STARTS, (1.25, 1.5), (4, 6, 8)))
    if set(rates) != choices or not np.isfinite(list(rates.values())).all():
        raise ValueError("expected all 18 rank and time choices")
    _close(
        [min(rates.values()), max(rates.values())],
        ref["sensitivity"]["ranges"]["growth_per_s"],
        "tracked rates",
    )
    return dict(
        dt_us=run["dt_s"] * 1e6,
        rates=[rates[k] for k in sorted(rates)],
        nominal=rates[NOMINAL],
        errors_pct=np.array(errors) * 100,
        screen=checks["direction"],
        summary=run["summary"],
    )


def compare(grid, clock, grid_modes, clock_modes):
    """Use one native-clock RMS for each release, never the subsampled clock comparison."""
    if grid["source"] != clock["source"]:
        raise ValueError("different solver builds")
    for label in ("U16", "U24"):
        name = beam_clock.inputs(CODES[label])[0]
        if clock["runs"][CODES[label]] != dict(grid["runs"][name], name=name):
            raise ValueError(f"{label} control differs between archives")
        if clock_modes["inputs"][label]["sha256"] != grid_modes["inputs"][label]["sha256"]:
            raise ValueError(f"{label} mode tracking used different histories")
    rows = {
        k: _row(k, clock, clock_modes) if k == "U16-24" else _row(k, grid, grid_modes)
        for k in CODES
    }
    for n in (16, 24):
        first, second = f"U{n}", f"B{n}"
        pair = grid["comparisons"][beam_clock.inputs(CODES[second])[0]]
        if pair["base"] != beam_clock.inputs(CODES[first])[0]:
            raise ValueError("wrong uniform control")
        _rms(rows, first, second, pair["windows"])
    pair = clock["comparisons"]["u16-24 / u24-24"]
    if not pair["matched"] or pair["samples"] != clock["runs"]["u16-24"]["case"]["steps"]:
        raise ValueError("unmatched clock")
    _rms(rows, "U16-24", "U24", pair["windows"])
    return rows


def _rms(rows, first, second, windows):
    if [(w["start_s"], w["end_s"]) for w in windows] != WINDOWS:
        raise ValueError("unexpected waveform windows")
    for label, side in ((first, "original_rms"), (second, "other_rms")):
        r = rows[label]
        for field, peak in (("twist_deg", "peak_twist_deg"), ("tip_z_m", "peak_tip_m")):
            values = [w["fields"][field][side] for w in windows]
            if not all(0 <= v <= r["summary"][peak] for v in values):
                raise ValueError("RMS outside peak bounds")
            if r.setdefault(field, values) != values:
                raise ValueError(f"{label} RMS differs between equal-clock pairs")


def amplitudes(rows):
    lines = [
        "| Run | Peak tip (µm) | Tip RMS (µm) | Peak twist (mdeg) | Twist RMS (mdeg) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, r in rows.items():
        tip = " / ".join(f"{v * 1e6:.4g}" for v in r["tip_z_m"])
        twist = " / ".join(f"{v * 1e3:.4g}" for v in r["twist_deg"])
        s = r["summary"]
        lines.append(
            f"| {label} | {s['peak_tip_m'] * 1e6:.4g} | {tip} | {s['peak_twist_deg'] * 1e3:.4g} | {twist} |"
        )
    return "\n".join(lines)


def figure(rows):
    """Matched motion poles and the independent quarter-chord tip fit criterion."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    ink, muted, grid = "#172e42", "#506678", "#d8e1e7"
    blue, orange = "#006e87", "#b75021"
    fig = Figure(figsize=(10.3, 4.15), facecolor="white")
    left, right = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.174, right=0.89, top=0.80, bottom=0.24, wspace=0.15)
    for ax in (left, right):
        ax.set_ylim(len(rows) - 0.48, -0.52)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=7, colors=muted, labelsize=10)
        ax.axhspan(0.5, 2.5, color="#edf6f8", zorder=-3)
        ax.grid(axis="x", color=grid, lw=0.7)
        ax.set_axisbelow(True)
        ax.axhline(2.5, color=grid)
    left.set_xticks([-1, 0, 1, 2, 3])
    rates = [v for r in rows.values() for v in r["rates"]]
    left.set_xlim(min(-1.04, min(rates) - 0.15), max(3.1, max(rates) + 0.15))
    left.axvline(0, color=muted, lw=1.1)
    right.set_xticks([0, 10, 20, 30, 40, 50])
    right.set_xlim(-1, max(51, max(max(r["errors_pct"]) for r in rows.values()) + 2))
    right.axvline(20, color=ink, lw=1.1, ls=(0, (4, 3)))
    for ax, title in (
        (left, "A    Tracked growth rate (s⁻¹)"),
        (right, "B    Tip fit residual (%)"),
    ):
        ax.set_title(title, loc="left", pad=17, color=ink, size=12, weight="bold")
    for ax, x, name, align in (
        (left, -0.445, "Run", "left"),
        (left, -0.072, "Step (µs)", "right"),
        (right, 1.04, "Screen", "left"),
    ):
        ax.text(x, 1.105, name, transform=ax.transAxes, ha=align, color=muted, size=9)
    symbols = [("o", ink), ("s", "#008699"), ("^", orange)]
    for j, (label, r) in enumerate(rows.items()):
        color = blue if label.startswith("U") else orange
        left.text(
            -0.445,
            j,
            label,
            transform=left.get_yaxis_transform(),
            va="center",
            color=color,
            size=10,
            weight="bold",
        )
        left.text(
            -0.072,
            j,
            f"{r['dt_us']:.2f}",
            transform=left.get_yaxis_transform(),
            va="center",
            ha="right",
            color=muted,
        )
        right.text(
            1.04, j, r["screen"], transform=right.get_yaxis_transform(), va="center", color=ink
        )
        rates = r["rates"]
        left.hlines(j, min(rates), max(rates), lw=1.0, color=color, alpha=0.6)
        left.scatter(rates, j + np.linspace(-0.17, 0.17, len(rates)), color=color, s=12, alpha=0.62)
        left.scatter(r["nominal"], j, marker="D", color=color, edgecolor="white", s=53, zorder=3)
        if r["screen"] in ("growth", "decay"):
            left.annotate(
                f"{r['nominal']:+.3f}".replace("-", "−"),
                xy=(min(rates), j),
                xytext=(-8, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                color=ink,
                size=9,
            )
        for (marker, tone), x in zip(symbols, r["errors_pct"]):
            right.scatter(
                x, j, marker=marker, color=tone, edgecolor="white", lw=0.9, s=58, zorder=3
            )
    for ax, styles, labels in (
        (left, [("o", muted), ("D", ink)], ["18 fits", "Reference fit"]),
        (right, symbols, [f"From {t:.2f} s" for t in STARTS]),
    ):
        handles = [Line2D([], [], marker=m, color=c, ls="none", ms=6) for m, c in styles]
        ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.50, -0.15),
            labelcolor=muted,
            ncol=len(styles),
            frameon=False,
            fontsize=9,
            handlelength=1,
            columnspacing=1.25,
        )
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", type=Path, default=STUDIES)
    p.add_argument("--out", type=Path, help="write the figure to a new PNG")
    args = p.parse_args(argv)
    if args.out and (args.out.exists() or args.out.suffix != ".png"):
        p.error("use a new .png path")
    grid, clock, gm, cm = (
        json.loads((args.studies / f"beam-{suffix}.json").read_text())
        for suffix in ("grid", "clock", "tracking-grids", "tracking-clocks")
    )
    rows = compare(grid, clock, gm, cm)
    print(beam_grid.table(grid), beam_clock.table(clock), amplitudes(rows), sep="\n\n")
    if args.out:
        figure(rows).savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
