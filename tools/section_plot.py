"""Plot matched six-component span reports from the three-fluid study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style


def render(base, cut, out):
    style()
    origin = np.array(base["origins_m"])
    if not np.array_equal(origin, cut["origins_m"]) or any(
        item["station"]["index"] != 0
        or item["step"] != base["step"]
        or item["time_s"] != base["time_s"]
        for item in (base, cut)
    ):
        raise ValueError("use the same saved instant, spanwise stations and root cut")
    rows = [(base, BLUE, "Initial"), (cut, TEAL, "Redesigned")]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.808, bottom=0.115, hspace=0.59, wspace=0.235)
    _heading(
        fig,
        "How much bending do the skins carry?",
        f"Clamped wing with two sealed chambers    /    section cuts at {1000 * base['time_s']:.0f} ms    /    moments about the quarter chord",
    )
    a, b, c, d = ax.flat
    y = 1000 * origin[:, 1]
    for sign, (item, color, label) in zip((-1, 1), rows):
        hist = item["root_history"]
        times = 1000 * item["time_s"] / item["step"] * np.array([r["step"] for r in hist])
        values = 1000 * np.array([r["elastic_bending_Nm"] for r in hist])
        a.plot(times, values, ".-", label=label, c=color)
        a.scatter(
            times[np.argmin(values)],
            np.min(values),
            s=42,
            facecolor=color,
            edgecolor="white",
            zorder=4,
        )
        b.plot(y, 1000 * np.array(item["elastic"])[:, 3], ".-", color=color)
        detail = item["station"]
        mx = 1000 * np.array(detail["by_layer"])[:, 3]
        i = np.arange(len(mx))
        c.barh(i + 0.19 * sign, mx, height=0.34, color=color)
        c.text(
            0.02,
            0.93 - 0.09 * (sign + 1) / 2,
            f"{label}    {100 * (mx[0] + mx[-1]) / mx.sum():.1f}% on skins",
            color=color,
            transform=c.transAxes,
            weight="bold",
            va="center",
            fontsize=9.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.93, pad=1.5),
        )
        c.set_yticks(i, [f"{k}" for k in i])
    lo, hi = a.get_ylim()
    a.set_ylim(lo, hi + 0.23 * (hi - lo))
    a.axvline(1000 * base["time_s"], color=RED, ls=":", lw=1.3)
    a.set(xlabel="Time (ms)", ylabel="Elastic root Mₓ (mN m)")
    a.set_title("Saved bending history", loc="left")
    a.legend(
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.39, 0.81),
        frameon=True,
        facecolor="white",
        framealpha=1,
        edgecolor="none",
    )
    b.set(xlabel="Distance from the root (mm)", ylabel="Elastic Mₓ (mN m)")
    b.set_title("Spanwise transfer", loc="left")
    c.grid(axis="y", visible=False)
    c.set(xlabel="Elastic Mₓ by layer (mN m)", ylabel="Layer from lower skin")
    c.set_title("Contributions at the root", loc="left")
    c.set_ylim(-0.6, len(i) + 1)
    d.set_title("Balance on the initial wing", loc="left")
    applied = sum(np.array(x)[:, 3] for x in base["applied_outboard"].values())
    inertia = np.array(base["inertia_outboard"])[:, 3]
    d.plot(y, 1000 * inertia, c=TEAL, label="Inertia")
    d.plot(y, -1000 * applied, c=RED, label="− Applied")
    d.plot(y, 1000 * (inertia - applied), c=BLUE, lw=2, label="Sum")
    d.scatter(
        y,
        1000 * np.array(base["action"])[:, 3],
        facecolors="none",
        edgecolors=DARK,
        s=34,
        label="Cut action",
        zorder=4,
    )
    d.legend(ncol=2, loc="lower right")
    d.set(xlabel="Distance from the root (mm)", ylabel="Moment (mN m)")
    for x in (a, b, d):
        x.margins(x=0.03)
    fig.text(
        0.055,
        0.026,
        "Each dot in the history is one saved frame. The two designs reach their largest saved bending moments at different times.",
        fontsize=9.5,
        color="#496579",
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("initial", type=Path)
    p.add_argument("redesigned", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    render(json.loads(a.initial.read_text()), json.loads(a.redesigned.read_text()), a.out)


if __name__ == "__main__":
    main()
