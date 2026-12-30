"""Plot preserved chambers, redistributed material and matched time histories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.mesh import chord_stations
from tools.figures import BLUE, DARK, GOLD, RED, TEAL, _heading, _save, plt, style


def render(data, dest):
    from matplotlib.patches import Rectangle

    style()
    w = data["input"]
    nx, ny, nz = w["shape"]
    sx = 1000 * w["span_m"] * np.linspace(0, 1, ny + 1)
    sy = 1000 * w["chord_m"] * chord_stations(nx, cosine=w.get("cosine", 1.0))
    runs = data["runs"]
    cuts = sorted(k for k in runs if k.startswith("cut-"))
    if not cuts:
        raise ValueError("include the completed redesign with --growth in tools.pocket_study")
    last = cuts[-1]
    histories = {
        k: {name: np.asarray(x) for name, x in q.items()} for k, q in data["traces"].items()
    }
    t = 1000 * histories["loaded"]["time_s"]
    fig, ax = plt.subplots(3, 2, figsize=(12.4, 10.4), gridspec_kw={"height_ratios": [1.07, 1, 1]})
    fig.subplots_adjust(left=0.082, right=0.963, bottom=0.111, top=0.825, wspace=0.23, hspace=0.64)
    _heading(
        fig,
        "An elastic wing with two sealed chambers",
        f"Exterior LES   /   {w['cells_per_chord']} sites per chord   /   {w['speed_m_s']:g} m/s freestream   /   {w['gust_frequency_Hz']:g} Hz gust   /   All {w['steps']:,} steps per run",
    )
    for a, label, name in [
        (ax[0, 0], "loaded", "Initial wing"),
        (ax[0, 1], last, f"After {len(cuts)} redesigns" if len(cuts) > 1 else "After one redesign"),
    ]:
        r = runs[label]
        a.set_title(
            f"{name}   ·   {1000 * r['mass_kg']:.3f} g   ·   {r['cell_count']:,} cells", loc="left"
        )
        a.grid(False)
        a.pcolormesh(
            sx,
            sy,
            r["layer_counts"],
            cmap="Blues",
            vmin=1,
            vmax=nz,
            edgecolors="#ffffff37",
            linewidth=0.3,
        )
        for q, col in zip(w["pockets"], [TEAL, RED]):
            (i, j, lo), (u, v, hi) = q["cells"]
            x, y = sx[j], sy[i]
            a.add_patch(Rectangle((x, y), sx[v] - x, sy[u] - y, fc=col, ec="white", lw=1.2))
            a.text(
                (x + sx[v]) / 2,
                (y + sy[u]) / 2,
                q["name"].capitalize(),
                fontsize=10,
                ha="center",
                va="center",
                color="white",
                weight="bold",
            )
        if label == last and len(cuts) > 1:
            change = data["evolution"]["cycles"][-1]
            for kind, marker, col in (
                ("regrown_ids", "P", "#57d1a4"),
                ("removed_ids", "X", "#db6144"),
            ):
                ijk = np.asarray(np.unravel_index(np.asarray(change[kind], dtype=int), w["shape"]))
                for i, j in set(zip(*ijk[:2])):
                    a.scatter(
                        (sx[j] + sx[j + 1]) / 2,
                        (sy[i] + sy[i + 1]) / 2,
                        marker=marker,
                        color=col,
                        s=75,
                        linewidths=0.75,
                        edgecolors="white",
                        zorder=4,
                    )
        a.set_xticks(
            [sx[0], sx[-1] * 0.25, sx[-1] * 0.5, sx[-1] * 0.75, sx[-1]],
            ["Root", "25%", "50%", "75%", "Tip"],
        )
        a.set_ylim(sy[-1], sy[0])
        a.set_yticks([sy[0], np.mean([sy[0], sy[-1]]), sy[-1]], ["LE", "½", "TE"])
    fig.text(
        0.523,
        0.605,
        (
            "Darker blue indicates more solid layers. In the last update, + marks a column with regrowth and × marks removal."
            if len(cuts) > 1
            else "Darker blue indicates more solid layers. Colored boxes show the enclosed fluids under the skins."
        ),
        ha="center",
        size=9.4,
        color="#496579",
    )
    for a, title, unit in zip(
        ax[1:].flat,
        (
            "Mean chamber pressure",
            "Vertical tip motion",
            "Change in tip motion from internal fluid",
            "Highest stress anywhere on the wing",
        ),
        ("Gauge pressure (Pa)", "Motion (mm)", "Difference (µm)", "von Mises (kPa)"),
    ):
        a.set_title(title, loc="left", fontsize=12)
        a.set_ylabel(unit)
        a.set_xlim(0, t[-1])
    for a in ax[2]:
        a.set_xlabel("Physical time (ms)")
    for key, col in (("front", TEAL), ("aft", RED)):
        ax[1, 0].plot(
            t, histories["loaded"][key + "_mean_Pa"], color=col, label=key.capitalize(), lw=1.5
        )
    for label, desc, col in (("loaded", "Initial", BLUE), (last, "Redesigned", RED)):
        ax[1, 1].plot(t, 1e3 * histories[label]["tip_z_m"], color=col, label=desc)
        ax[2, 1].plot(t, 1e-3 * histories[label]["cell_stress_Pa"], color=col, label=desc, lw=1.45)
    p = histories["passive"]["tip_z_m"]
    ax[2, 0].plot(t, 1e6 * (p - histories["empty"]["tip_z_m"]), color=GOLD, label="Neutral − empty")
    ax[2, 0].plot(
        t,
        1e6 * (histories["loaded"]["tip_z_m"] - p),
        color=DARK,
        label="Pressurized − neutral",
        lw=1.15,
    )
    for a in ax[1:].flat:
        a.margins(y=0.16)
        a.legend(
            loc="upper center",
            ncol=2,
            fontsize=8.8,
            bbox_to_anchor=(0.5, 1.055),
            columnspacing=1.15,
        )
    fig.text(
        0.06,
        0.032,
        "Neutral chambers start at zero gauge pressure. Empty chambers preserve the same voids and exert no force. Each comparison uses the same gust.",
        size=9.25,
        color="#496579",
    )
    _save(fig, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    render(json.loads(args.report.read_text()), args.out)


if __name__ == "__main__":
    main()
