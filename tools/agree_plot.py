"""AGREE pressure points and prescribed hysteresis. Requires the plots extra."""

from __future__ import annotations

import numpy as np

from tools import agree_data as ag

INK, MUTED = "#182E43", "#4B6273"
COLORS = ("#AC4920", "#006F78", "#7554AB", "#526571", "#865675", "#4B7EB3")


def _label(case):
    parts = [f"{case['n']}/c"]
    if case["domain"] != ("tunnel" if case["name"] == "orbit" else "wide"):
        parts.append(case["domain"])
    if case["registration"]:
        parts.append("+½ grid")
    if case["harmonics"] != 5:
        parts.append("sine")
    if case["lattice_speed"] != 0.05:
        parts.append(f"lattice {case['lattice_speed']:g}")
    return "  ".join(parts)


def _loop(ax, angle, values, color, label):
    ax.plot(
        np.rad2deg(np.r_[angle, angle[0]]),
        np.r_[values, values[0]],
        lw=1.45,
        color=color,
        label=label,
    )


def render(summary, ref, curves, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = summary["runs"]
    labels = sorted(
        {_label(r["case"]) for r in entries.values()},
        key=lambda s: ("lattice" in s, int(s.split("/")[0]), s),
    )
    if len(labels) > len(COLORS):
        raise ValueError("Please compare at most six configurations per figure.")
    styles = {name: (COLORS[i], ("o", "s", "^", "v", "P", "X")[i]) for i, name in enumerate(labels)}
    fig = plt.figure(figsize=(12.4, 7.8), facecolor="white")
    layout = fig.add_gridspec(
        2,
        6,
        top=0.843,
        left=0.077,
        right=0.98,
        bottom=0.139,
        height_ratios=(1.3, 1),
        hspace=0.55,
        wspace=0.93,
    )
    loop = fig.add_subplot(layout[0, :3])
    cycles = fig.add_subplot(layout[0, 3:])
    lower = [fig.add_subplot(layout[1, i : i + 2]) for i in (0, 2, 4)]
    fig.text(
        0.077,
        0.948,
        "AGREE v2    /    Prescribed pitch and static pressure",
        color=INK,
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.077,
        0.907,
        "NACA 64-418     •     Prescribed from measured angles at nominal 3.5 Hz"
        "     •     One periodic span plane",
        color=MUTED,
        fontsize=11,
    )
    for ax in [loop, cycles, *lower]:
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5EBEE", lw=0.85)
        ax.spines[["top", "right"]].set_visible(False)
        for name in ("left", "bottom"):
            ax.spines[name].set_color("#CAD6DE")
        ax.axhline(0, color="#8CA1B3", lw=0.65)
    title = dict(loc="left", fontsize=11, color=INK, weight="bold", pad=8)
    loop.set_title("Elastic-axis moment    /    Re 580,000", **title)
    loop.set_xlabel("Pitch angle (degrees)", color=MUTED)
    loop.set_ylabel("Moment coefficient", color=MUTED)
    _loop(loop, ref.angle, ref.cm, INK, "Inferred from motion")
    for i in (ref.n_up // 2, ref.n_up + (len(ref.cm) - ref.n_up) // 2):
        loop.annotate(
            "",
            xy=(np.rad2deg(ref.angle[i + 5]), ref.cm[i + 5]),
            xytext=(np.rad2deg(ref.angle[i - 5]), ref.cm[i - 5]),
            arrowprops=dict(arrowstyle="-|>", color=INK, mutation_scale=13),
        )
    cycles.set_title("Fluid work per cycle    /    J over 1.37 m span", **title)
    cycles.set_xlabel("Scored cycle", color=MUTED)
    cycles.set_xticks(np.arange(1, 7))
    target = summary["reference"]["dynamic"]["loop_J"]
    cycles.axhline(target, color=INK, lw=1.3)
    cycles.text(
        0.025,
        target,
        f"Inferred loop   {target:+.3f} J",
        transform=cycles.get_yaxis_transform(),
        ha="left",
        va="bottom",
        color=INK,
        fontsize=9,
    )
    rejected = []
    for key in sorted(curves, key=lambda k: labels.index(_label(entries[k]["case"]))):
        entry = entries[key]
        speed_control = entry["case"]["lattice_speed"] != 0.05
        label = _label(entry["case"])
        color, symbol = styles[label]
        if not entry["checks"].get("passes_tunnel_check", True):
            rejected.append(label)
            continue
        angle, binned = curves[key]
        if not speed_control:
            _loop(loop, angle, binned.mean(axis=0), color, label)
        y = entry["orbit"]["closed_J"]
        cycles.plot(
            np.arange(1, 7),
            y,
            lw=1.25,
            color=color,
            marker=symbol,
            ls="--" if speed_control else "-",
            markersize=5,
            label=f"{label} mean   {np.mean(y):+.3f} J",
        )
    cycles.margins(y=0.17)
    if len(curves) > len(rejected):
        cycles.legend(loc="center right", frameon=False, fontsize=9, labelcolor="linecolor")
    if rejected:
        fig.text(
            0.077,
            0.434,
            "Excluded from pitch panels after failed symmetry checks   •   "
            + ", ".join(rejected)
            + ". The static tests use a separate domain.",
            color=MUTED,
            fontsize=9,
        )
    loop.legend(frameon=False, loc="best", fontsize=8.5, labelcolor="linecolor")
    points = sorted(ref.static[k][0] for k in ref.static)
    series = [
        label
        for label in labels
        if any("static" in item and _label(item["case"]) == label for item in entries.values())
    ]
    # Categorical groups keep concurrent results and their ranges visible.
    offsets = np.linspace(-0.21, 0.21, len(series) + 1)
    for ax, key, heading in zip(
        lower,
        ("CL", "CD", "CM_quarter"),
        ("Lift coefficient", "Pressure drag coefficient", "Moment coefficient at c/4"),
    ):
        ax.set_title(heading, **title)
        ax.set_xlabel("Incidence (degrees)", color=MUTED)
        ax.set_xticks(np.arange(len(points)), [f"{p:.2f}" for p in points])
        ax.set_xlim(-0.47, len(points) - 0.53)
        for edge in range(1, len(points)):
            ax.axvline(edge - 0.5, lw=0.7, color="#E5EBEE", ls=":")
        ax.margins(y=0.1)
        seen = set()
        for item in entries.values():
            if "static" not in item:
                continue
            record = item["static"]
            group = points.index(record["angle_deg"])
            point = record["coefficients"][key]
            if group not in seen:
                ax.scatter(
                    [group + offsets[0]], [point["target"]], marker="D", color=INK, s=35, zorder=3
                )
                seen.add(group)
            label = _label(item["case"])
            color, symbol = styles[label]
            x = group + offsets[series.index(label) + 1]
            ax.vlines(
                x,
                min(point["four_block_means"]),
                max(point["four_block_means"]),
                lw=1.3,
                color=color,
            )
            ax.scatter(
                [x],
                [point["mean_pressure"]],
                alpha=0.90,
                marker=symbol,
                color=color,
                s=37,
                edgecolors="white",
                linewidths=0.45,
                zorder=4,
            )
    fig.text(
        0.077,
        0.061,
        "Static, Re 500,000    •    Navy diamonds show the experiment. "
        "Colored means and four-block ranges follow in grid order   " + "   /   ".join(series),
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.077,
        0.027,
        "Adapted from D. Gkiolas & M. Manolesos (2026), AGREE v2"
        f"    •    doi.org/{ag.DOI}    •    CC BY 4.0   creativecommons.org/licenses/by/4.0/",
        fontsize=8.5,
        color=MUTED,
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
