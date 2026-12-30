"""Plot accepted FSI2 cycles and resolution checks, or redraw from compact plot data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("tip_x_m", "tip_z_m", "drag_N_m", "lift_N_m")
RAW = ("raw_drag_N_m", "raw_lift_N_m")
INK, MUTED, GREEN = "#132c41", "#435c72", "#007369"
GOLD, MISS, LINE = "#ad5013", "#aa4720", "#c0cdd7"
BAND, MID = "#e6eef7", "#657c9b"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _row(path):
    c, s = (_read(path / f"{stem}.json") for stem in ("case", "summary"))
    if (
        c["kind"] != "flag-dynamic"
        or not s["settled"]
        or not s["horizon_reached"]
        or not c["displaced_mass"]
        or not c["correct_pressure"]
        or c["elements"] != [112, 6]
    ):
        raise ValueError(
            f"expected a settled, mass- and pressure-corrected 112×6 FSI2 run at {path}"
        )
    metrics = {}
    for key in (*KEYS, *RAW):
        metric = s["metrics"][key]
        ref = metric["revised"]
        metrics[key] = dict(
            amplitude=metric["amplitude"],
            midrange=metric["midrange"],
            frequency_Hz=metric["frequency_Hz"],
            reference_amplitude=ref["reference_amplitude"],
            reference_midrange=ref["reference_midrange"],
            reference_frequency_Hz=ref["reference_frequency_Hz"],
            amplitude_error_pct=100.0 * ref["amplitude_relative_error"],
            amplitude_pass=ref["amplitude_pass"],
        )
    return dict(
        run=path.name,
        cells=c["cells_per_diameter"],
        dt_ms=1e3 * s["duration_s"] / s["steps"],
        modes=c["modes"],
        enrich=c["enrich"],
        sweeps=c["ib_iterations"],
        duration_s=s["duration_s"],
        start_s=s["vertical_crossings_s"][-3],
        end_s=s["vertical_crossings_s"][-1],
        passed=s["passed"],
        metrics=metrics,
    )


def _baseline(row):
    return (row["modes"], row["enrich"], row["sweeps"]) == (8, 3, 6)


def _inputs(paths):
    rows = [_row(path) for path in paths]
    if len(set(r["run"] for r in rows)) != len(rows):
        raise ValueError("each supplied run must have a distinct folder name")
    order = sorted(
        range(len(rows)),
        key=lambda i: (
            not _baseline(rows[i]),
            rows[i]["cells"],
            -rows[i]["dt_ms"],
            rows[i]["sweeps"],
            rows[i]["modes"],
        ),
    )
    baseline = [i for i in order if _baseline(rows[i])]
    if not baseline:
        raise ValueError("supply at least one baseline case with eight modes and six wall sweeps")
    # Select the finest grid and shortest time step, independently of the errors.
    i = baseline[-1]
    row = rows[i]
    with np.load(paths[i] / "trace.npz", allow_pickle=False) as data:
        time = data["time_s"]
        left, right = np.searchsorted(time, [row["start_s"], row["end_s"]])
        selected = slice(max(0, left - 1), min(len(time), right + 1))
        series = {key: data[key][selected] for key in ("time_s", *KEYS, *RAW)}
    if series["time_s"][0] > row["start_s"] or series["time_s"][-1] < row["end_s"]:
        raise ValueError("trace does not cover the chosen time interval")
    return dict(cycle_run=row["run"], results=[rows[i] for i in order]), series


def _number(value, precision=2):
    return f"{value:.{precision}f}".replace("-", "−")


def _label(metric, scale, reference=False):
    key = "reference_" if reference else ""
    mid = _number(scale * metric[key + "midrange"])
    amplitude = _number(scale * metric[key + "amplitude"])
    return f"{mid} ± {amplitude}   ·   {metric[key + 'frequency_Hz']:.3f} Hz"


def _cycles(plt, bundle, series):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    row = next(r for r in bundle["results"] if r["run"] == bundle["cycle_run"])
    fig = plt.figure(figsize=(13.1, 8.8))
    fig.text(0.067, 0.94, "Turek–Hron FSI2    /    Two settled cycles", size=22, weight="bold")
    fig.text(
        0.067,
        0.894,
        f"{row['cells']} sites per diameter     ·     {row['dt_ms']:.4f} ms per step     ·     "
        f"{row['modes']} modes with quadratic enrichment     ·     Re = 100",
        size=12,
        color=MUTED,
    )
    handles = [
        Line2D([], [], color=GREEN, linewidth=2.5, label="Tip motion or corrected force"),
        Line2D([], [], color=GOLD, linestyle=(0, (4, 2)), linewidth=1.8, label="Raw force"),
        Patch(color=BAND, label="Published range"),
        Line2D([], [], color=MID, linestyle=(0, (2, 2)), linewidth=1.6, label="Published midrange"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.062, 0.87),
        ncol=4,
        frameon=False,
        fontsize=11.5,
        handlelength=2.3,
        columnspacing=2.2,
        borderaxespad=0,
    )
    titles = ("Streamwise tip motion (mm)", "Vertical tip motion (mm)", "Drag (N/m)", "Lift (N/m)")
    for i, key in enumerate(KEYS):
        left, bottom = 0.074 + 0.492 * (i % 2), 0.545 - 0.362 * (i // 2)
        ax = fig.add_axes([left, bottom, 0.404, 0.202])
        m = row["metrics"][key]
        scale = 1e3 if i < 2 else 1.0
        mid, amp = scale * m["reference_midrange"], scale * m["reference_amplitude"]
        ax.axhspan(mid - amp, mid + amp, color=BAND, zorder=0)
        ax.axhline(mid, color=MID, linewidth=1.25, linestyle=(0, (2, 2)), zorder=1)
        y = scale * series[key]
        low, high = min(mid - amp, np.min(y)), max(mid + amp, np.max(y))
        if i >= 2:
            raw = series["raw_" + key]
            low, high = min(low, np.min(raw)), max(high, np.max(raw))
            ax.plot(series["time_s"], raw, color=GOLD, linewidth=1.55, linestyle=(0, (4, 2)))
        ax.plot(series["time_s"], y, color=GREEN, linewidth=2.05)
        ax.set_xlim(row["start_s"], row["end_s"])
        margin = 0.10 * (high - low)
        ax.set_ylim(low - margin, high + margin)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10], prune="both"))
        ax.grid(axis="x", color="#fff", linewidth=0.85)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", which="both", length=0, pad=7, colors=MUTED, labelsize=10.5)
        ax.text(0, 1.28, titles[i], transform=ax.transAxes, size=13.3, weight="bold")
        ax.text(
            0,
            1.103,
            "Terra    " + _label(m, scale),
            transform=ax.transAxes,
            size=9.7,
            color=GREEN,
            weight="bold",
        )
        ax.text(
            1.0,
            1.103,
            "Ref.    " + _label(m, scale, True),
            transform=ax.transAxes,
            size=9.7,
            color=MUTED,
            ha="right",
        )
        if i >= 2:
            ax.set_xlabel("Time (s)", color=MUTED, labelpad=7, fontsize=11)
    fig.text(
        0.067,
        0.047,
        "The bands show extrema from the revised reference. The curves use accepted steps without filtering.",
        fontsize=10.6,
        color=MUTED,
    )
    fig.text(
        0.067,
        0.024,
        "Forces are on the complete cylinder and beam. Corrected values include estimated displaced-fluid inertia.",
        fontsize=10.6,
        color=MUTED,
    )
    return fig


def _other_miss(r):
    return not r["passed"] and all(r["metrics"][key]["amplitude_pass"] for key in KEYS)


def _case_label(r):
    label = f"{r['cells']} sites   ·   {r['dt_ms']:.3f} ms"
    if (r["modes"], r["enrich"]) != (8, 3):
        label += f"   ·   {r['modes']} modes"
    if r["sweeps"] != 6:
        label += f"   ·   {r['sweeps']} sweeps"
    return label + (" *" if _other_miss(r) else "")


def _errors(plt, bundle):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.transforms import blended_transform_factory

    rows = bundle["results"]
    extra = sum(not _baseline(r) for r in rows)
    n = len(rows)
    gap = 0.48 if extra else 0
    height = 3.6 + 0.62 * (n + gap)
    fig = plt.figure(figsize=(15.0, height))
    fig.text(0.04, 1 - 0.48 / height, "FSI2 amplitude errors by resolution", size=22, weight="bold")
    fig.text(
        0.04,
        1 - 0.82 / height,
        "Signed difference from the revised reference as a percentage of its amplitude. Positive values indicate larger oscillations.",
        size=12,
        color=MUTED,
    )
    handles = [
        Patch(color=BAND, label="Target within ±10%"),
        Line2D(
            [], [], linestyle="none", marker="o", color=GREEN, markersize=8, label="Within target"
        ),
        Line2D(
            [], [], linestyle="none", marker="D", color=MISS, markersize=7, label="Outside target"
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            color=MUTED,
            markerfacecolor="white",
            markeredgewidth=1.4,
            markersize=7,
            label="Raw force",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.035, 1 - 1.02 / height),
        ncol=4,
        frameon=False,
        borderaxespad=0,
        fontsize=11.5,
        columnspacing=2.4,
        handletextpad=0.5,
    )
    bottom, top = 1.35 / height, 1 - 1.98 / height
    labels = ("Tip x", "Tip z", "Drag", "Lift")
    values = [m["amplitude_error_pct"] for row in rows for m in row["metrics"].values()]
    low = min(-40, 10 * np.floor((min(values) - 4) / 10))
    high = max(50, 10 * np.ceil((max(values) + 4) / 10))
    pitch = max(20, 10 * np.ceil((high - low) / 50))
    y = np.arange(n, dtype=float)
    if extra:
        y[-extra:] += gap
    for i, key in enumerate(KEYS):
        left = 0.244 + 0.187 * i
        ax = fig.add_axes([left, bottom, 0.124, top - bottom])
        ax.set_ylim(n - 0.5 + gap, -0.5)
        ax.set_xlim(low, high)
        ax.set_xticks(np.arange(np.ceil(low / pitch), np.floor(high / pitch) + 1) * pitch)
        ax.tick_params(axis="x", colors=MUTED, labelsize=9.5, length=0, pad=8)
        ax.set_yticks([])
        ax.axvspan(-10, 10, color=BAND)
        ax.axvline(0, color=MID, linewidth=0.9)
        ax.spines["left"].set_visible(False)
        ax.text(
            0,
            1.0,
            labels[i] + " (%)",
            transform=ax.transAxes,
            weight="bold",
            fontsize=12,
            va="bottom",
        )
        if i == 0:
            fig.text(
                0.04, top, "Sites per diameter and step", weight="bold", fontsize=12, va="bottom"
            )
        if extra:
            ax.axhline(n - extra - 0.5 + gap / 2, color=LINE, linewidth=1)
        for j, r in enumerate(rows):
            yy, m = y[j], r["metrics"][key]
            if i == 0:
                ax.text(
                    0.04,
                    yy,
                    _case_label(r),
                    transform=blended_transform_factory(fig.transFigure, ax.transData),
                    color=INK,
                    fontsize=10.6,
                    va="center",
                )
            value = m["amplitude_error_pct"]
            if i > 1:
                raw = r["metrics"]["raw_" + key]["amplitude_error_pct"]
                ax.plot([raw, value], [yy, yy], color=MID, linewidth=1.1, zorder=2)
                ax.plot(raw, yy, "o", mfc="white", mec=MUTED, mew=1.35, ms=7.2, zorder=3)
            color, marker = (GREEN, "o") if m["amplitude_pass"] else (MISS, "D")
            ax.plot(value, yy, marker=marker, mfc=color, mec="white", mew=0.7, ms=9.4, zorder=4)
            ax.text(
                1.30,
                yy,
                f"{value:+.1f}".replace("-", "−"),
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="right",
                color=color,
                fontsize=11.4,
                weight="bold",
            )
    fig.text(
        0.04,
        0.48 / height,
        "Filled points use the measured tip motion or corrected force. A line connects each raw force to its corrected value.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.23 / height,
        "The baseline uses eight modes and six wall sweeps. "
        + (
            "* All four amplitudes passed, but a midrange or frequency missed its target."
            if any(map(_other_miss, rows))
            else "The full comparison also checks midrange, frequency and settling."
        ),
        fontsize=10.5,
        color=MUTED,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", help="completed FSI2 directories")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument(
        "--from-data", type=Path, help="redraw using a previously generated data pair"
    )
    options = parser.parse_args()
    if bool(options.from_data) == bool(options.paths):
        parser.error("supply simulation directories or --from-data")
    if options.from_data:
        bundle = _read(options.from_data / "plot-data.json")
        with np.load(options.from_data / "cycles.npz", allow_pickle=False) as f:
            series = dict(f)
    else:
        bundle, series = _inputs(options.paths)
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.edgecolor": LINE,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.9,
            "path.simplify": False,
        }
    )
    options.out.mkdir(parents=True, exist_ok=False)
    (options.out / "plot-data.json").write_text(
        json.dumps(bundle, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(options.out / "cycles.npz", **series)
    for key, fig in (
        ("cycles", _cycles(plt, bundle, series)),
        ("amplitudes", _errors(plt, bundle)),
    ):
        fig.savefig(options.out / (key + ".png"), dpi=145, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
