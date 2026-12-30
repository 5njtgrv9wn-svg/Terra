"""Compare two wing-design objectives and their physical cuts."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from terra.mesh import chord_stations
from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style


def plot(data, dest):
    wing = data["wing"]
    nx, ny, nz = wing["shape"]
    style()
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.6))
    fig.subplots_adjust(left=0.082, right=0.965, bottom=0.144, top=0.799, hspace=0.67, wspace=0.27)
    _heading(
        fig,
        "Vibration and stress after each physical cut",
        f"Clamped NACA 0012   /   {wing['gust_frequency_Hz']:g} Hz gust   /   {wing['cells_per_chord']} fluid cells per chord   /   {nx} × {ny} × {nz} structural cells",
    )
    motion, risk = axes[0, :]
    motion.set_title("Tip amplitude at the forcing frequency", loc="left")
    risk.set_title("Maximum von Mises stress at saved times", loc="left")
    n = len(data["harmonic"]["cycles"])
    t = np.arange(n + 1)
    for a in (motion, risk):
        a.set_xticks(t, labels=["Full"] + list(range(1, n + 1)))
        a.set_xlabel("Design cycle")
        a.margins(x=0.07, y=0.16)
    motion.set_ylabel("Amplitude  (mm)")
    risk.set_ylabel("Stress  (kPa)")
    shape = ListedColormap(plt.cm.PuBuGn(np.linspace(0.13, 0.956, nz - 1)))
    bins = BoundaryNorm(np.arange(1.5, nz + 1.5), nz - 1, clip=True)
    edges = chord_stations(nx, cosine=wing.get("cosine", 1.0))
    span = np.linspace(0, wing["span_m"] * 1e3, ny + 1)
    for a, case, color, mark, title in zip(
        axes[1, :],
        ["harmonic", "static"],
        [TEAL, BLUE],
        ["o", "s"],
        ["Vibration objective", "Compliance objective"],
    ):
        rows = [data["original"]] + data[case]["cycles"]
        for panel, key, scale in [(motion, "tip_m", 1e3), (risk, "peak_stress_Pa", 1e-3)]:
            panel.plot(
                t,
                [q[key] * scale for q in rows],
                label=title,
                marker=mark,
                color=color,
                lw=1.75,
                markersize=6,
            )
        if case == "harmonic":
            motion.scatter(
                t[1:],
                [1e3 * r["predicted"]["cut_tip_m"] for r in rows[1:]],
                color=RED,
                marker="x",
                lw=1.45,
                s=42,
                label="Frozen load",
            )
        retained = np.asarray(data[case]["through_thickness_cells"])
        a.grid(False)
        im = a.pcolormesh(
            span, edges, retained, norm=bins, cmap=shape, edgecolors="white", linewidth=0.4
        )
        a.set(
            xlabel="Distance from clamp  (mm)",
            ylabel="Chord fraction",
            ylim=(1, 0),
            yticks=[0, 0.25, 0.5, 0.75, 1],
        )
        a.set_title(f"{title}   /   {rows[-1]['mass_kg'] * 1e3:.3f} g", loc="left")
        a.set_title("Final cut", loc="right", fontdict={"size": 9, "color": "#496579"})
    handles, labels = motion.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="center", bbox_to_anchor=(0.367, 0.861), frameon=False)
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([0.475, 0.046, 0.344, 0.019]),
        orientation="horizontal",
        ticks=np.arange(2, nz + 1),
        drawedges=False,
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, pad=3)
    fig.text(0.23, 0.052, "Retained layers through thickness", va="center", color=DARK, fontsize=10)
    _save(fig, dest)
