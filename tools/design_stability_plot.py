"""Replot the physical-cut stability comparison using the archived JSON alone."""

from __future__ import annotations

import numpy as np

from tools.figures import BLUE, DARK, GOLD, RED, TEAL, _heading, _save, plt, style


def render(data, out):
    if data["pilot"]:
        raise ValueError("generate the full grid and basis comparison first")
    style()
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12.6, 9.4))
    fig.subplots_adjust(left=0.102, bottom=0.114, right=0.961, top=0.81, hspace=0.59, wspace=0.31)
    _heading(
        fig,
        "Changing the internal wing structure",
        "NACA 0012  /  80 mm chord  /  160 mm span  /  same outer skin  /  linear attached flow, two free tips",
    )
    full, harmonic, stress = [data["designs"][k] for k in ("Full", "Harmonic", "Stress")]

    def metrics(x):
        return np.array(
            [
                x["solid_mass_kg"],
                x["mounted"]["dry_clamped_first_Hz"],
                x["finite_wing"][-1]["clamped_divergence_m_s"],
            ]
        )

    a.set_title("Clamped wing relative to the full solid", loc="left")
    a.axhline(0, color=DARK, lw=0.9)
    for shift, label, color, item in [
        (-0.18, "Harmonic cut", GOLD, harmonic),
        (0.18, "Stress cut", TEAL, stress),
    ]:
        y = (metrics(item) / metrics(full) - 1) * 100
        bars = a.bar(np.arange(3) + shift, y, width=0.34, color=color, label=label)
        a.bar_label(bars, fmt="%+.1f", padding=3, fontsize=9)
    a.set_xticks([0, 1, 2], ["Solid mass", "First dry\nfrequency", "Divergence\nspeed"])
    a.set(ylabel="Change (%)", ylim=(-40, 34))
    a.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.38))

    b.set_title("Mounted wing with the original fixture", loc="left")
    panels = [f"{v['m']} × {v['n']}" for v in full["finite_wing"]]
    for label, item, color, symbol, size in [
        ("Full", full, BLUE, "o", 5),
        ("Harmonic", harmonic, GOLD, "o", 9),
        ("Stress", stress, TEAL, "+", 7),
    ]:
        b.plot(
            panels,
            [v["speed_m_s"] for v in item["finite_wing"]],
            color=color,
            label=label,
            lw=1.2,
            marker=symbol,
            markersize=size,
            markerfacecolor="white" if label == "Harmonic" else color,
            markeredgewidth=1.5,
        )
    b.set(ylabel="Neutral speed (m/s)", xlabel="Chord × span panels")
    b.legend(loc="upper right")

    c.set_title("What changes if the mass is restored?", loc="left")

    def u(row):
        return next(v["speed_m_s"] for v in row["finite_wing"] if v["m"] == 8)

    cases = [full, harmonic, stress]
    for k, (color, name) in enumerate([(BLUE, "Full"), (GOLD, "Harmonic"), (TEAL, "Stress")]):
        item = cases[k]
        values = [u(item), u(item.get("changed_fixture", item))]
        c.plot(
            [0, 1],
            values,
            color=color,
            marker="o" if k < 2 else "+",
            markersize=6 if k == 0 else 10,
            markeredgewidth=1.6,
            markerfacecolor="white" if k == 1 else color,
            lw=1.7,
            label=name,
        )
    c.set_xticks([0, 1], ["Fixed fixture", "Restored mass,\nCG and inertia"])
    c.set(xlim=(-0.13, 1.13), ylim=(11.08, 11.224), ylabel="Neutral speed (m/s)")
    c.text(0.48, 0.94, "8 × 16 panels", transform=c.transAxes, color=DARK, fontsize=9, ha="center")

    d.set_title("Stress cut after the initial load is released", loc="left")
    for idx, col in [(2, RED), (0, BLUE)]:
        r = stress["releases"][idx]
        d.plot(
            r["time_s"],
            np.array(r["pitch_deg"]) * 1e3,
            color=col,
            lw=1.4,
            label=f"{r['pole']['speed_m_s']:.2f} m/s",
        )
    d.legend(loc="upper left", ncol=2)
    d.set(ylabel="Tip pitch (millidegrees)", xlabel="Time (s)", xlim=(0, 1.2))
    fig.text(
        0.06,
        0.029,
        "Ten clamped modes. Divergence uses 18 × 36 panels. The lower panels use 8 × 16. "
        "The two cuts have nearly coincident neutral speeds.",
        fontsize=9.4,
        color="#496579",
    )
    _save(fig, out)
