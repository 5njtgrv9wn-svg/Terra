"""AGREE matched-trajectory subgrid and load comparison."""

from __future__ import annotations

import numpy as np

from tools import agree_closure as ctl
from tools import agree_data as ag
from tools.agree_plot import INK, MUTED

STYLES = (("Smagorinsky", "#006F78", "o"), ("WALE", "#AB4920", "s"))
METHODS = ("contact", "near", "far", "extrapolated", "total")


def render(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13.2, 8.7), facecolor="white")
    layout = fig.add_gridspec(
        2, 4, top=0.805, bottom=0.195, left=0.067, right=0.98, wspace=0.40, hspace=0.57
    )
    fig.text(
        0.066,
        0.943,
        "AGREE v2     /     The subgrid model and the wall loads",
        size=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.066,
        0.902,
        f"NACA 64-418     •     {summary['cells_per_chord']} cells per chord     •     One span plane     •     Identical prescribed angles",
        color=MUTED,
        size=11,
    )
    title = dict(loc="left", color=INK, fontsize=11.5, weight="bold", pad=11)

    def style(ax):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C9D4DA")
        ax.grid(axis="y", color="#E1E9ED", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", colors=MUTED, labelsize=8.6, length=2, pad=4)

    lines = ("-", "--", ":")
    edges = np.asarray(summary["histogram_lower_edges"])
    orbit = summary["cases"]["orbit"]
    rejected = {
        model: label
        for model, (label, _, _) in zip(ctl.MODELS, STYLES)
        if model not in orbit["models"]
        or not orbit["models"][model]["checks"]["passes_tunnel_check"]
    }
    if rejected:
        if "rejected_wale" in orbit:
            step = orbit["rejected_wale"]["first_rejected_step"]
            note = (
                f"WALE stopped at step {step:,}. The pitch and work panels show Smagorinsky alone."
            )
        else:
            note = f"Excluded from pitch and work panels after failed symmetry checks   •   {', '.join(rejected.values())}"
        fig.text(
            0.066,
            0.867,
            note,
            color=INK,
            size=9,
        )
    for j, (condition, label) in enumerate(
        (
            ("static4", "Static at 4.182°     /     Re 500,000"),
            ("orbit", "Prescribed pitch     /     Re 580,000"),
        )
    ):
        ax = fig.add_subplot(layout[0, 2 * j : 2 * j + 2])
        style(ax)
        ax.set_title(label, **title)
        ax.set_xlabel("Eddy viscosity / molecular viscosity", color=MUTED, fontsize=10)
        ax.set_ylabel("Fraction at or above value", color=MUTED, fontsize=9.5)
        ax.axvline(1, color="#90A6B7", lw=0.9)
        record = summary["cases"][condition]
        for model, (_, color, _) in zip(ctl.MODELS, STYLES):
            if condition == "orbit" and model in rejected:
                continue
            stats = record["models"][model]["nu_sgs_over_nu"]
            for ring, ls in zip(ctl.RINGS, lines):
                hist = np.asarray(stats[ring]["histogram"])
                ccdf = np.cumsum(hist[::-1])[::-1] / hist.sum()
                ax.semilogx(edges[1:], ccdf[1:], color=color, lw=1.65, ls=ls)
        ax.set_xlim(1e-5, 1e4)
        ax.set_ylim(-0.025, 1.04)
        ax.set_xticks(10.0 ** np.arange(-5, 5))
        if j == 0:
            handles = [
                Line2D([], [], color=color, marker=marker, label=name, lw=1.5)
                for name, color, marker in STYLES
            ]
        else:
            handles = [
                Line2D([], [], color=MUTED, ls=ls, label=label, lw=1.7)
                for ls, label in zip(lines, ("Cut-link sites", "First ring", "Second ring"))
            ]
        ax.legend(
            handles=handles, loc="lower left", frameon=False, fontsize=8.7, labelcolor="linecolor"
        )

    for j, key in enumerate((*ctl.COEFFICIENTS, "work")):
        ax = fig.add_subplot(layout[1, j])
        style(ax)
        motion = key == "work"
        name = ("Lift coefficient", "Drag coefficient", "Moment at c/4", "Cycle work (J)")[j]
        ax.set_title(name, **title)
        ax.set_xticks(range(len(METHODS)), ["Cut", "1.5h", "2.5h", "Wall", "Load"])
        ax.set_xlim(-0.44, 4.44)
        ax.axhline(0, color="#90A6B7", lw=0.9)
        if not motion:
            ref = summary["static_reference"][key]
            ax.axhline(ref, lw=1.4, color=INK)
        for model, (_, color, marker), dx in zip(ctl.MODELS, STYLES, (-0.12, 0.12)):
            if motion and model in rejected:
                continue
            values = summary["cases"]["orbit" if motion else "static4"]["models"][model]
            if motion:
                scores = [values["projections"][k]["sampled_cycle_work_J"] for k in METHODS]
                full = values["orbit"]["mean_closed_J"]
            else:
                scores = [np.asarray(values["static_blocks"][k])[:, j] for k in METHODS]
                full = values["sampling"]["full"][key]
            scores = np.asarray(scores)
            x = np.arange(len(scores)) + dx
            ax.vlines(x, scores.min(axis=1), scores.max(axis=1), color=color, lw=1.4)
            ax.scatter(x, scores.mean(axis=1), color=color, s=31, marker=marker, zorder=3)
            ax.scatter(x[-1], full, facecolors="none", edgecolors=color, s=91, marker="D", zorder=4)
        ax.margins(y=0.12)
    fig.text(
        0.066,
        0.132,
        "Left three panels show static pressure references in navy and four-block ranges. "
        f"The last shows six cycles. The inferred loop supplies {summary['inferred_work_J']:+.3f} J.",
        color=MUTED,
        size=9.1,
    )
    fig.text(
        0.066,
        0.097,
        "Cut, 1.5h, 2.5h and Wall use pressure alone. Load is the total reaction on the same schedule. "
        "Open diamonds show all-step means.",
        color=MUTED,
        size=9.1,
    )
    fig.text(
        0.066,
        0.050,
        "Adapted from D. Gkiolas & M. Manolesos (2026), AGREE v2"
        f"    •    doi.org/{ag.DOI}    •    CC BY 4.0   creativecommons.org/licenses/by/4.0/",
        color=MUTED,
        size=8.8,
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
