"""Plot the finite-wing neutral-speed study and directly integrated responses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, read, style


def figure(study, dest):
    data = read(study, "vortex")
    refs = data["goland"]
    style()
    fig = plt.figure(figsize=(12.5, 8.6))
    _heading(
        fig,
        "A finite wing crosses from damped to growing oscillation",
        "Goland cantilever   /   linear vortex lattice with a convected wake   /   0.05° incidence removed at release",
    )
    grid = fig.add_gridspec(
        3,
        2,
        width_ratios=(1.36, 1),
        left=0.089,
        bottom=0.10,
        right=0.965,
        top=0.787,
        hspace=0.60,
        wspace=0.25,
    )
    cases = ["goland-155", "goland-neutral", "goland-180"]
    for i, (name, color, desc) in enumerate(
        zip(cases, [BLUE, TEAL, RED], ["Decay", "Neutral", "Growth"])
    ):
        ax = fig.add_subplot(grid[i, 0])
        row = data["releases"][name]
        if read(study / name, "status")["status"] != "complete":
            raise ValueError(f"incomplete calculation for {name}")
        with np.load(study / name / "trajectory.npz") as trajectory:
            t = trajectory["time_s"]
            pitch = np.rad2deg(trajectory["tip_pitch_rad"])
        ax.plot(t, pitch, color=color, linewidth=1.35)
        ax.fill_between(t, pitch, color=color, alpha=0.075)
        ax.set(xlim=(0, 1.75), xticks=np.arange(0, 1.76, 0.25), ylabel="Tip pitch  (°)")
        if i == 2:
            ax.set_xlabel("Time from release  (s)")
        speed = row["pole"]["speed_m_s"]
        ax.set_title(f"{desc}   /   {speed:.2f} m/s", loc="left", color=color)
        g = row["tip_pitch_fits"]["late"]["growth_per_s"]
        value = "≈ 0" if abs(g) < 0.0001 else f"{g:+.2f}".replace("-", "−")
        ax.text(
            1,
            1.105,
            f"Fitted rate   {value} s⁻¹",
            ha="right",
            va="bottom",
            fontsize=9.8,
            transform=ax.transAxes,
        )
    panels = grid[:, 1].subgridspec(2, 1, hspace=0.56)
    ax = fig.add_subplot(panels[0])
    ax.set_title("Neutral speed of the cantilever", loc="left")
    for n, color, marker in [(18, TEAL, "o"), (6, BLUE, "s")]:
        rows = [
            r
            for r in refs + data["sensitivities"]
            if r["n"] == n and r["coordinates"] == 8 and r["wake_chords"] == 15 and r["mirror_root"]
        ]
        ax.plot(
            [r["m"] for r in rows],
            [r["speed_m_s"] for r in rows],
            marker=marker,
            color=color,
            label=f"{n} span panels",
        )
    uref = refs[-1]["reference_m_s"]
    ax.axhline(uref, ls="--", color=DARK, lw=1.1)
    ax.text(
        23.8,
        uref - 0.36,
        f"Reference at 6 × 18    {uref:g} m/s",
        fontsize=9.2,
        ha="right",
        va="top",
    )
    ax.set(
        xticks=[6, 12, 18, 24],
        xlim=(5, 25),
        ylim=(165.6, 177.8),
        xlabel="Panels along the chord",
        ylabel="Speed  (m/s)",
    )
    ax.legend(loc="upper right")
    ax = fig.add_subplot(panels[1])
    ax.set_title("Neutral speed of Terra’s spring wing", loc="left")
    for mirror, color, marker, label in [
        (False, BLUE, "o", "Free aerodynamic root"),
        (True, TEAL, "s", "Mirrored root"),
    ]:
        rows = [r for r in data["spring_wing"] if r["mirror_root"] == mirror]
        x = [f"{r['m']} × {r['n']}" for r in rows]
        ax.plot(x, [r["speed_m_s"] for r in rows], marker=marker, color=color, label=label)
    ax.set(xlabel="Chord × span panels", ylabel="Speed  (m/s)", ylim=(9.75, 11.48))
    ax.legend(loc="center right")
    _save(fig, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figure(args.study, args.out)


if __name__ == "__main__":
    main()
