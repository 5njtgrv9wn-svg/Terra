"""Regenerate the plunge comparison plots from the compact checked archives."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from terra.plunge import Plunge
from tools.plunge_dry import holder_case

INK = "#192f45"
FAINT = "#e0e8ed"
MUTED = "#53697d"
WARM = "#bd5625"
TEAL = "#00756e"
BLUE = "#43509b"
PLUM = "#6f4e7c"


def setup(plt):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": FAINT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "legend.frameon": False,
        }
    )


def _heading(fig, title, deck, foot):
    fig.text(0.062, 0.955, title, size=17, weight="bold", va="top")
    fig.text(0.062, 0.886, deck, size=10.5, color=MUTED, va="top")
    fig.text(0.062, 0.042, foot, fontsize=9.0, color=MUTED, va="bottom")


def pulse(plt, rows, dry, inertia):
    rows = sorted(rows, key=lambda r: r["case"]["cells_per_chord"])
    fig = plt.figure(figsize=(11.5, 5.0))
    _heading(
        fig,
        "Stationary water   /   Wing response after a short root motion",
        "PTFE cantilever   ·   100 mm chord   ·   150 mm span   ·   0.4 mm root translation   ·   No imposed current",
        "The laboratory frequency comes from Cleaver et al. §3.2. The periodic projection and unbounded panels are separate inertia models.",
    )
    ax = fig.add_axes([0.08, 0.215, 0.44, 0.54])
    bx = fig.add_axes([0.715, 0.215, 0.254, 0.54])
    ax.set_title("Tip displacement relative to the root", loc="left")
    ax.set_ylabel("Midchord travel (mm)")
    ax.set_xlabel("Time in reference chord transits,  t U / c", labelpad=7)
    ax.grid(axis="y", color=FAINT)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvspan(0, 0.7, color=FAINT, alpha=0.6)
    ax.set_xlim(0, 8)
    entries = []
    for row, color in zip(rows, [BLUE, TEAL]):
        n = row["case"]["cells_per_chord"]
        data = row["signals"]
        ax.plot(
            data["time_c"],
            1.0e3 * np.asarray(data["tip_relative_m"]),
            color=color,
            lw=1.65,
            label=f"{n} cells per chord",
        )
        comparison = row["summary"]["comparison"]
        entries.append((f"Coupled   {n}/c", comparison["windows"]["all"]["balance"]["Sr_c"], color))
    ax.legend(loc="lower right", fontsize=9)
    for row in rows:
        n = row["case"]["cells_per_chord"]
        match = next(
            d
            for d in inertia
            if d["cells_per_chord"] == n
            and d["wall_cells"] == row["case"]["wall_cells"]
            and d["offset_dx"] == 0
            and d.get("grip_m", 0) == row["specimen"]["grip_m"]
        )
        entries.append((f"Projection   {n}/c", match["no_slip"]["Sr_c"], PLUM))
    entries.extend(
        [
            ("Unbounded panels", dry["panel_study"][-1]["water_Sr"][0], MUTED),
            ("Experiment", comparison["reference_Sr_c"], WARM),
        ]
    )
    bx.set_title("Oscillation frequency", loc="left")
    bx.set_xlabel("Strouhal number,  f c / U", labelpad=7)
    bx.grid(axis="x", color=FAINT)
    bx.set_xticks([0, 0.4, 0.8, 1.2, 1.6])
    bx.set_xlim(0, 1.82)
    yy = np.arange(len(entries))
    bx.set_yticks(yy, [e[0] for e in entries])
    bx.set_ylim(-0.65, len(entries) - 0.35)
    for y, (_, v, c) in zip(yy, entries):
        bx.hlines(y, 0, v, color=c, lw=2.0)
        bx.scatter(v, y, s=38, c=c, zorder=3)
        bx.text(
            v + 0.067,
            y,
            f"{v:.3f}" if c != WARM else f"{v:.2f}",
            va="center",
            fontsize=9.4,
            color=c,
            weight="bold",
        )
    return fig


def _phase(ax, signal, key, color, name, scale=1.0):
    def closed(array):
        return np.r_[array, array[0]] * scale

    mean = closed(signal[key + "_mean"])
    std = closed(signal[key + "_std"])
    x = np.r_[signal["phase"], 1.0]
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, lw=0)
    ax.plot(x, mean, color=color, label=name, lw=1.9)


def _points(ax, label, rows, name, allowance):
    ax.set_title(label, loc="left", size=10.7, pad=7)
    ax.grid(axis="x", color=FAINT)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_yticks(range(len(rows)), [x[0] for x in rows])
    ax.locator_params(axis="x", nbins=4)
    extent = []
    for i, (_, row, color) in enumerate(rows):
        d = row["summary"]["comparison"]
        v = d["windows"]["all"][name]
        ref = d["reference"][name]
        extent.extend([v, ref - allowance, ref + allowance])
        ax.errorbar(
            ref, i + 0.14, xerr=allowance, color=WARM, marker="D", lw=1.1, ms=5, capsize=2.6
        )
        ax.scatter(v, i - 0.14, c=color, s=36, zorder=3)
    a, b = min(extent), max(extent)
    ax.set_xlim(a - 0.16 * (b - a), b + 0.16 * (b - a))


def driven(plt, flex, rigid):
    data = flex["signals"]
    control = rigid["signals"]
    n = flex["case"]["cells_per_chord"]
    span = 1000 * (flex["specimen"]["span_m"] - flex["specimen"]["grip_m"])
    cycles = len(data["cycles"])
    if (
        n != rigid["case"]["cells_per_chord"]
        or len(control["cycles"]) != cycles
        or flex["case"]["steps_per_chord"] != rigid["case"]["steps_per_chord"]
    ):
        raise ValueError("comparison requires a matched driven pair")
    fig = plt.figure(figsize=(11.5, 6.8))
    _heading(
        fig,
        "Driven wing   /   Tip motion and lift with an exposed root",
        f"Re = 10,000  ·  15° incidence  ·  f c / U = 0.30  ·  {span:.0f} mm flexible span  ·  {n} cells and {flex['case']['steps_per_chord']} steps per chord  ·  Last {cycles} cycles",
        "Circles show calculations. Diamonds mark readings from Cleaver et al. Figs. 5 and 8 with visual reading allowances.",
    )
    a = fig.add_axes([0.077, 0.475, 0.392, 0.291])
    b = fig.add_axes([0.567, 0.475, 0.392, 0.291])
    for ax in [a, b]:
        ax.grid(axis="y", color=FAINT)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("Root phase,  t / T")
    a.set_title("Cycle mean at each phase", loc="left")
    b.set_title("Water force on the wing", loc="left")
    a.set_ylabel("Absolute height (mm)")
    b.set_ylabel("Lift coefficient")
    _phase(a, data, "root_z_m", MUTED, "Root", 1.0e3)
    _phase(a, data, "tip_z_m", TEAL, "PTFE tip", 1.0e3)
    _phase(b, control, "CL", BLUE, "Steel")
    _phase(b, data, "CL", TEAL, "PTFE")
    for ax in (a, b):
        ax.legend(
            ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.997), borderaxespad=0, fontsize=9
        )
    # Keep the directly imposed rigid motion out of the elastic transfer tests.
    c = fig.add_axes([0.083, 0.145, 0.224, 0.16])
    d = fig.add_axes([0.409, 0.145, 0.224, 0.16])
    e = fig.add_axes([0.73, 0.145, 0.224, 0.16])
    rows = [("PTFE", flex, TEAL)]
    _points(c, "Absolute tip / root gain", rows, "gain", 0.02)
    _points(d, "Tip lag (degrees)", rows, "lag_deg", 2.0)
    _points(e, "Mean lift coefficient", [("Steel", rigid, BLUE), *rows], "mean_CL", 0.05)
    return fig


def protocol():
    """All named cases in the 12/16 grid and 360/720 time study."""
    cases = {("pulse-12", 720): Plunge()}
    for steps in (360, 720):
        for suffix, c in [("", Plunge(cells_per_chord=16)), ("-grip", holder_case())]:
            pulse_case = replace(c, steps_per_chord=steps, steps=8 * steps)
            cases["pulse" + suffix, steps] = pulse_case
            wing = replace(
                pulse_case, condition="driven", steps=round(13 * steps / c.Sr_c), snapshots=97
            )
            cases["wing" + suffix, steps] = wing
            if not suffix:
                cases["rigid", steps] = replace(wing, rigid=True)
    return cases


def matrix(rows):
    """Require the declared inputs before presenting controlled differences."""
    expected = protocol()
    found = {}
    for row in rows:
        if not row.get("astra_sha256") or row["astra_sha256"] != rows[0]["astra_sha256"]:
            raise ValueError("all plunge controls require the same recorded ASTRA solver")
        c = Plunge(**row["case"])
        match = [
            k
            for k, p in expected.items()
            if abs(p.reference_speed_m_s - c.reference_speed_m_s) < 1.0e-14
            and replace(p, reference_speed_m_s=c.reference_speed_m_s) == c
        ]
        if len(match) != 1:
            raise ValueError("input does not match a documented plunge case")
        key = match[0]
        if key in found:
            raise ValueError("duplicate plunge comparison")
        if c.condition == "driven" and len(row["signals"]["cycles"]) != 10:
            raise ValueError("a driven comparison needs all ten cycles")
        found[key] = row
    missing = set(expected) - set(found)
    if missing:
        raise ValueError(f"missing plunge cases {sorted(missing)}")
    return found


def sensitivity(plt, comparisons):
    """Compare both time steps, supports and the rigid control at equal Re."""
    fig = plt.figure(figsize=(11.5, 6.4))
    _heading(
        fig,
        "Time step and clamp position   /   16 cells per chord",
        "Exposed root   ·   Two free spans   ·   Both use the reported bending parameter and the full 150 mm planform.",
        "Orange whiskers indicate reading allowances for Figs. 5 and 8. The impulse frequency is reported directly in §3.2.",
    )

    def panel(pos, title, key, allowance):
        ax = fig.add_axes(pos)
        ax.set_title(title, loc="left", size=11.5)
        names = ["pulse", "pulse-grip"] if key == "Sr_c" else ["wing", "wing-grip"]
        labels = ["150 mm", "144 mm"]
        if key == "mean_CL":
            names.append("rigid")
            labels.append("Steel")
        ends = []
        for i, name in enumerate(names):
            y = len(names) - i - 1
            values = []
            for steps in (360, 720):
                r = comparisons[name, steps]["summary"]["comparison"]
                w = r["windows"]["all"]
                values.append(w["balance"]["Sr_c"] if key == "Sr_c" else w[key])
            ref = r["reference_Sr_c"] if key == "Sr_c" else r["reference"][key]
            ends.extend([*values, ref - allowance, ref + allowance])
            ax.plot(values, [y + 0.14, y - 0.14], color=MUTED, linewidth=1)
            ax.plot(
                values[0],
                y + 0.14,
                marker="s",
                color=BLUE,
                ms=6.5,
                ls="",
                label="360 steps per chord" if i == 0 else None,
            )
            ax.plot(
                values[1],
                y - 0.14,
                marker="o",
                color=TEAL,
                ms=7,
                ls="",
                label="720 steps per chord" if i == 0 else None,
            )
            ax.errorbar(
                ref,
                y,
                xerr=allowance or None,
                color=WARM,
                marker="D",
                lw=1.3,
                ms=5.5,
                capsize=3,
                label="Experiment" if i == 0 else None,
            )
        lo, hi = min(ends), max(ends)
        pad = 0.11 * max(hi - lo, 0.02)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.5, len(names) - 0.5)
        ax.set_yticks(range(len(names)), labels[::-1])
        ax.grid(axis="x", color=FAINT)
        ax.locator_params(axis="x", nbins=5)
        return ax

    a = panel([0.137, 0.505, 0.345, 0.193], "Stationary-water frequency,  f c / U", "Sr_c", 0)
    panel([0.61, 0.505, 0.345, 0.193], "Driven tip / root gain", "gain", 0.02)
    panel([0.137, 0.155, 0.345, 0.209], "Driven tip lag (degrees)", "lag_deg", 2.0)
    panel([0.61, 0.155, 0.345, 0.209], "Mean lift coefficient", "mean_CL", 0.05)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.055, 0.807),
        ncol=3,
        columnspacing=2,
        handletextpad=0.4,
    )
    return fig


def reflected_pairs(controls, images):
    """Only pair runs that differ by the reflected source, with the same ASTRA."""
    pairs = {}
    for image in images:
        c = Plunge(**image["case"])
        name = "rigid" if c.rigid else "wing-grip" if c.condition == "driven" else "pulse-grip"
        if name in pairs:
            raise ValueError("duplicate reflected boundary case")
        base = controls[name, 360]
        if not c.root_image or replace(c, root_image=False) != Plunge(**base["case"]):
            raise ValueError("root control differs by more than the reflected source")
        if base["astra_sha256"] != image["astra_sha256"]:
            raise ValueError("root control used a different ASTRA solver")
        if not image["summary"].get("root_image"):
            raise ValueError("root comparison lacks a symmetry record")
        if c.condition == "driven" and len(image["signals"]["cycles"]) != 10:
            raise ValueError("expected ten cycles of reflected motion")
        pairs[name] = (base, image)
    if len(pairs) != 3:
        raise ValueError("provide a pulse and both driven root controls")
    return pairs


def root_figure(plt, pairs):
    fig = plt.figure(figsize=(11.5, 7.9))
    _heading(
        fig,
        "Effect of a reflected wing at the root",
        "Same periodic lattice and motion   ·   16 cells per chord   ·   360 steps per chord   ·   144 mm free PTFE span",
        "Shading shows one standard deviation across ten driven cycles. In the reflected case both halves occupy the same water domain.",
    )
    desc = [("Exposed root", BLUE), ("Reflected wing", TEAL)]
    a = fig.add_axes([0.087, 0.517, 0.388, 0.205])
    b = fig.add_axes([0.569, 0.517, 0.388, 0.205])
    axis = [
        a,
        b,
        fig.add_axes([0.087, 0.157, 0.388, 0.205]),
        fig.add_axes([0.569, 0.157, 0.388, 0.205]),
    ]
    for ax in axis:
        ax.grid(axis="y", color=FAINT)
        ax.axhline(0, color=MUTED, lw=0.75)
    a.set_title("Root pulse in stationary water", loc="left")
    a.set_xlim(0, 8)
    a.set_xlabel("Time in reference chord transits,  t U / c")
    a.set_ylabel("Relative tip height (mm)")
    for row, (name, color) in zip(pairs["pulse-grip"], desc):
        data = row["signals"]
        a.plot(
            data["time_c"],
            1.0e3 * np.asarray(data["tip_relative_m"]),
            color=color,
            lw=1.65,
            label=name,
        )
    panels = [
        ("wing-grip", "relative_tip_m", "Driven PTFE wing", "Relative tip height (mm)"),
        ("wing-grip", "CL", "Driven PTFE wing", "Lift coefficient"),
        ("rigid", "CL", "Driven steel wing", "Lift coefficient"),
    ]
    for ax, (key, field, title, ylabel) in zip(axis[1:], panels):
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("Root phase,  t / T")
        ax.set_ylabel(ylabel)
        for row, (label, color) in zip(pairs[key], desc):
            _phase(ax, row["signals"], field, color, label, 1 if field == "CL" else 1.0e3)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.055, 0.818),
        ncol=2,
        columnspacing=2,
        handletextpad=0.7,
    )
    return fig


def load_figure(plt, pairs):
    """Compare simulated strip loads. There is no experimental pressure map."""
    fig = plt.figure(figsize=(11.5, 8.1))
    _heading(
        fig,
        "Lift along the span   /   Local forces alternate near free edges",
        "16 cells and 360 steps per chord   ·   One physical half   ·   Three-harmonic fit over ten cycles   ·   74 snapshots",
        "Pairs are averages of adjacent strips. Shading spans the two five-cycle fits. Local values have no experimental reference.",
    )
    for count, bottom, width in ((1, 0.492, "6.25 mm strips"), (2, 0.144, "12.5 mm pairs")):
        axes = [fig.add_axes([x, bottom, 0.394, 0.223]) for x in (0.082, 0.566)]
        limits = [0]
        for ax, stem, title in zip(axes, ["wing-grip", "rigid"], ["Flexible PTFE", "Rigid steel"]):
            ax.set_title(title + "   /   " + width, loc="left")
            ax.grid(axis="y", color=FAINT)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            if count == 2:
                ax.set_xlabel("Distance from root / span")
            ax.set_ylabel("Local lift coefficient")
            ax.axhline(0, color=MUTED, lw=0.75)
            for row, (label, color) in zip(
                pairs[stem], [("Exposed root", BLUE), ("Reflected wing", TEAL)]
            ):
                fits = (
                    np.stack(
                        [
                            row["span_lift"][k]["by_harmonic_order"]["3"]["strip_CL"]
                            for k in ("all", "early", "late")
                        ]
                    )
                    .reshape(3, -1, count)
                    .mean(axis=-1)
                )
                limits.extend((fits.min(), fits.max()))
                all_cycles, a, b = fits
                edges = np.linspace(0, 1, len(all_cycles) + 1)
                ax.fill_between(
                    edges,
                    np.r_[a, a[-1]],
                    np.r_[b, b[-1]],
                    step="post",
                    color=color,
                    alpha=0.2,
                    lw=0,
                )
                ax.stairs(all_cycles, edges, baseline=None, color=color, lw=1.85, label=label)
        pad = 0.08 * (max(limits) - min(limits))
        for ax in axes:
            ax.set_ylim(min(limits) - pad, max(limits) + pad)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.055, 0.815),
        ncol=2,
        columnspacing=2,
        handletextpad=0.7,
    )
    return fig


def main(argv=None):
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("docs/studies/plunge.json"))
    p.add_argument("--dry", type=Path, default=Path("docs/studies/plunge-dry.json"))
    p.add_argument("--inertia", type=Path, default=Path("docs/studies/plunge-inertia.json"))
    p.add_argument("--root", type=Path, help="three archived matched root-image cases")
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = p.parse_args(argv)
    setup(plt)
    rows = json.loads(args.study.read_text())
    dry = json.loads(args.dry.read_text())
    inertia = json.loads(args.inertia.read_text())
    if len(rows) in (2, 4) and args.root is None:
        pulses = [r for r in rows if r["case"]["condition"] == "pulse"]
        if len(pulses) != 2:
            raise ValueError("two baseline pulse cases are required")
        figures = {"plunge-pulse": pulse(plt, pulses, dry, inertia)}
        if len(rows) == 4:
            wings = sorted(
                [r for r in rows if r["case"]["condition"] == "driven"],
                key=lambda row: row["case"]["rigid"],
            )
            figures["plunge-driven"] = driven(plt, *wings)
    else:
        runs = matrix(rows)
        figures = {
            "plunge-pulse": pulse(plt, [runs["pulse-12", 720], runs["pulse", 720]], dry, inertia),
            "plunge-driven": driven(plt, runs["wing-grip", 720], runs["rigid", 720]),
            "plunge-sensitivity": sensitivity(plt, runs),
        }
        if args.root is not None:
            pairs = reflected_pairs(runs, json.loads(args.root.read_text()))
            figures["plunge-root"] = root_figure(plt, pairs)
            figures["plunge-span"] = load_figure(plt, pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(args.out / (name + ".png"), dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    main()
