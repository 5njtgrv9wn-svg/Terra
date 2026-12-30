"""Replot a free-wing study using only its compact, checked JSON record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.figures import BLUE, DARK, GOLD, RED, TEAL, _heading, _save, plt, style


def render(study, out):
    style()
    groups = study["groups"]
    if not {"16", "24"} <= set(groups):
        raise ValueError("include the 16 and 24 cell series")
    by_tag = {v["tag"]: v for v in study["runs"].values()}
    fig, ax = plt.subplots(2, 2, figsize=(12.1, 8.8))
    fig.subplots_adjust(left=0.095, right=0.96, top=0.81, bottom=0.12, hspace=0.56, wspace=0.26)
    _heading(
        fig,
        "Free vibration after the gust ends",
        "Three-dimensional NACA 0012   /   two springs and six elastic modes   /   fitted from 0.30 to 1.00 s",
    )
    a, b, c, d = ax.flat
    a.set_title("Change in pitch amplitude", loc="left")
    b.set_title("Mechanical energy at 6 m/s", loc="left")
    c.set_title("Where the energy goes at 6 m/s", loc="left")
    d.set_title("Effect of pulse size at 9 m/s", loc="left")
    a.axhline(0, ls="--", lw=1, color=DARK)
    c.axvline(0, lw=1, color=DARK)
    a.set(xlabel="Speed (m/s)", ylabel="Pitch growth rate (s⁻¹)")
    b.set(xlabel="Time (s)", ylabel="Mechanical energy (µJ)")
    c.set(xlabel="Signed work or energy change (µJ)")
    d.set(xlabel="Time (s)", ylabel="Pitch per unit pulse (° s/m)")
    plot_levels = sorted(int(k) for k in groups)
    for i, n in enumerate(plot_levels):
        color = [BLUE, TEAL, RED, GOLD][i % 4]
        symbol = "os^D"[i % 4]
        label = f"{n} cells/chord"
        g = groups[str(n)]
        rows = [study["runs"][k] for k in g["rows"]]
        # Plot the actual samples. A broken response must remain visible.
        speed = np.array([r["speed"] for r in rows])
        rate = np.array(
            [(r["fit"]["windows"]["full"]["pitch"] or {}).get("growth_per_s", np.nan) for r in rows]
        )
        bounds = np.array([r["fit"]["range_per_s"] or [np.nan] * 2 for r in rows])
        a.vlines(speed, bounds[:, 0], bounds[:, 1], color=color, lw=3, alpha=0.5)
        a.plot(
            speed,
            rate,
            marker=symbol,
            c=color,
            ls="none" if g["failed_speeds"] else "-",
            label=label,
        )
        base = by_tag.get(f"rec-rad-spring-6-{n}")
        if base is None:
            continue
        h = np.array(base["history"])
        b.plot(h[:, 0], h[:, 4] * 1e6, c=color, label=label)
        w = base["budget"]
        values = [w["plunge_J"], w["pitch_J"], w["elastic_J"], -w["damping_J"], w["difference_J"]]
        width = 0.76 / max(len(plot_levels), 2)
        centers = np.arange(len(values)) + (i - 0.5 * (len(plot_levels) - 1)) * width
        c.barh(centers, np.array(values) * 1e6, color=color, height=width * 0.93)
    a.legend(loc="upper left")
    b.legend(loc="best", ncol=1)
    c.set_yticks(np.arange(5), ["Plunge", "Pitch", "Elastic", "Damping", "Net"])
    c.invert_yaxis()
    c.grid(axis="y", visible=False)
    for tag, label, color in [("9-24", "0.018 m/s", TEAL), ("9-tiny-24", "0.0018 m/s", RED)]:
        r = by_tag["rec-rad-spring-" + tag]
        h = np.array(r["history"])
        # 10 ms windows. Keep the largest absolute value in each.
        y = np.maximum(abs(h[:, 1]), abs(h[:, 2])) / r["gust_amplitude_m_s"]
        d.semilogy(h[:, 0], y, c=color, label=label)
    d.legend(loc="upper left", title="Input amplitude")
    for p in (a, b, d):
        p.margins(x=0.04)
    fig.text(
        0.063,
        0.044,
        "The dashed line marks zero growth. Bars show the spread across methods and time windows. The lower right uses absolute 10 ms maxima.",
        fontsize=9.3,
        color="#496579",
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    render(json.loads(a.study.read_text()), a.out)


if __name__ == "__main__":
    main()
