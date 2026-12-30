"""Compare loaded minus matched-control responses at two gas acoustic speeds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from terra.output import save_json
from tools.pipe import cases, comparisons

PAIRS = {
    "pulse": "control",
    "gas18": "gas18-control",
    "half-dt": "half-control",
    "gas18-half": "gas18-half-control",
}
# Window for the leading pulse and subsequent pressure ringing, in seconds.
WINDOW = (-0.0002, 0.003)


def difference(load, control, start):
    """Subtract *only* identical-clock cases with the same pre-event response."""
    keys = ("midpoint_p_Pa", "radial_m", "gas_drag_N", "diametral_x_Pa", "center_x_m")
    t = load["time_s"]
    if not np.array_equal(t, control["time_s"]):
        raise ValueError("pulse and control clocks differ")
    before = t <= start + 1e-14
    if not before.any() or t[-1] < start + WINDOW[1]:
        raise ValueError("time series must cover the pulse and response window")
    if any(not np.array_equal(load[k][before], control[k][before]) for k in keys):
        raise ValueError("response changed before application of the pulse")
    return {"time_s": t - start, **{k: load[k] - control[k] for k in keys}}


def select(data):
    t = data["time_s"]
    return (WINDOW[0] - 1e-14 <= t) & (t <= WINDOW[1] + 1e-14)


def peaks(data):
    result = {}
    for k in data:
        if k == "time_s":
            continue
        i = np.argmax(abs(data[k]))
        result[k] = dict(signed_peak=float(data[k][i]), time_after_start_s=float(data["time_s"][i]))
    return result


def relative_grid_difference(coarse, fine):
    """Relative L2 differences on common instants in the early window."""
    a, b = coarse["time_s"], fine["time_s"]
    common = np.gcd(len(a), len(b))
    left = np.arange(len(a) // common - 1, len(a), len(a) // common)
    right = np.arange(len(b) // common - 1, len(b), len(b) // common)
    if not np.allclose(a[left], b[right], atol=1e-14, rtol=0):
        raise ValueError("need coincident physical times")
    use = select(coarse)[left]
    result = {}
    for k in ("midpoint_p_Pa", "radial_m", "gas_drag_N"):
        v = fine[k][right[use]]
        if not np.linalg.norm(v):
            raise ValueError("no liquid pulse or drag response")
        result[k] = float(np.linalg.norm(coarse[k][left[use]] - v) / np.linalg.norm(v))
    return dict(samples=int(use.sum()), relative_L2=result)


def measure(root, *, feedback=True):
    metrics, raw = comparisons(root, feedback=feedback)
    if not metrics["paired_identical_before_pulse"] or not metrics["energy_check"]:
        raise ValueError("failed pairing or energy checks")
    cfg = cases(feedback=feedback)
    pulse = cfg["pulse"]["bore"]["inlet"]
    pairs = {}
    for name, control in PAIRS.items():
        if name not in cfg:
            continue
        v = dict(cfg[name], bore=dict(cfg[name]["bore"], inlet=0.0))
        if v != cfg[control]:
            raise ValueError("must vary only the inlet pressure")
        pairs[name] = difference(raw[name], raw[control], pulse["start_s"])
    grid = {}
    for low, high in (("pulse", "gas18"), ("half-dt", "gas18-half")):
        if high in pairs:
            if cfg[low]["lattice_speed"] != cfg[high]["lattice_speed"]:
                raise ValueError("different gas sound speeds")
            grid[low] = relative_grid_difference(pairs[low], pairs[high])
    traces = {}
    for k, v in pairs.items():
        pick = select(v)
        traces[k] = {q: v[q][pick] for q in ("time_s", "midpoint_p_Pa", "radial_m", "gas_drag_N")}
    return dict(
        **metrics,
        pulse=pulse,
        window_s=list(WINDOW),
        response={k: peaks(v) for k, v in pairs.items()},
        same_speed_refinement=grid,
        traces=traces,
    )


def plot(report, destination):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ink, slate, sea, sky, rust = "#15334b", "#456177", "#007c73", "#1d689d", "#ba5527"
    plt.rcParams.update(
        {
            "axes.edgecolor": "#c4d3da",
            "text.color": ink,
            "axes.labelcolor": slate,
            "xtick.color": slate,
            "ytick.color": slate,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.82, bottom=0.14, hspace=0.34, wspace=0.2)
    fig.text(
        0.085, 0.94, "How a liquid pressure pulse reaches the exterior flow", size=18, weight="bold"
    )
    fig.text(
        0.085,
        0.893,
        "Inside liquid  ·  clamped epoxy wall  ·  outside gas at 15 m/s     /     Each signal is the change from its own no-pulse run.",
        size=10,
        color=slate,
    )
    traces = report["traces"]
    a, b, c, d = axes.ravel()
    titles = [
        "Liquid pressure at mid-length",
        "Radial wall motion at mid-length",
        "Gas reaction at 173 m/s sound speed",
        "Gas reaction at 346 m/s sound speed",
    ]
    for i, (ax, title, unit) in enumerate(zip(axes.ravel(), titles, ["kPa", "nm", "µN", "µN"])):
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=10)
        ax.set_ylabel(unit, rotation=0, labelpad=15)
        ax.set_xlim(*(1000 * np.asarray(report["window_s"])))
        ax.axhline(0, color="#9ab2bd", lw=0.75)
        ax.axvspan(0, 0.6, color="#e9f2f3", zorder=-3)
        ax.grid(axis="y", color="#dce7eb", lw=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        if i >= 2:
            ax.set_xlabel("Time from pulse onset (ms)")
    base = traces["pulse"]
    t = np.asarray(base["time_s"])
    duration = report["pulse"]["duration_s"]
    inlet = report["pulse"]["peak_Pa"] * np.sin(np.pi * np.clip(t / duration, 0, 1)) ** 2
    a.plot(1e3 * t, 1e-3 * inlet, lw=1.25, ls="--", color=slate, label="Inlet")
    a.plot(
        1e3 * t, 1e-3 * np.asarray(base["midpoint_p_Pa"]), lw=1.6, color=sea, label="Section mean"
    )
    a.legend(frameon=False, fontsize=9)
    b.plot(1e3 * t, 1e9 * np.asarray(base["radial_m"]), lw=1.6, color=sea)
    for key, line in traces.items():
        m = report["metrics"][key]
        ax = c if m["gas_sound_speed_m_s"] < 250 else d
        n = m["gas_cells_per_diameter"]
        ax.plot(
            1e3 * np.asarray(line["time_s"]),
            1e6 * np.asarray(line["gas_drag_N"]),
            lw=1.4,
            ls="-" if n == 12 else "--",
            color=sky if n == 12 else rust,
            label=f"{n} cells per diameter",
        )
    limit = 1.25 * max(abs(x) for ax in [c, d] for x in ax.get_ylim())
    for ax in [c, d]:
        ax.set_ylim(-limit, limit)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.text(
        0.085,
        0.035,
        "Top row uses the 12-cell, 173 m/s case. Shading marks the inlet pulse. The gas signals are raw streamwise reactions on the wall.",
        size=9,
        color=slate,
    )
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path)
    source.add_argument("--redraw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    report = measure(args.runs) if args.runs else json.loads(args.redraw.read_text())
    args.out.mkdir(exist_ok=False, parents=True)
    save_json(args.out / "pipe.json", report)
    if args.plot:
        plot(report, args.out / "pipe.png")


if __name__ == "__main__":
    main()
