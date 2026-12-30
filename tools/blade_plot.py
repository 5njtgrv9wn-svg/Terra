"""Plot signed displacement and drag against the Tian et al. Table 4 endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.blade_audit import F0, TARGET, B, L, _history


def _input(path):
    def settings(name):
        return json.loads((path / f"{name}.json").read_text(encoding="utf-8"))

    config = settings("case")
    if (
        config.get("kind") != "blade"
        or settings("status").get("status") != "complete"
        or config.get("reynolds", 100) != 100
        or config.get("buoyant", False)
    ):
        raise ValueError("expected a completed unbuoyed Re=100 blade case")
    h = _history(path / "history.csv")
    if len(h) != config.get("steps", 12000):
        raise ValueError("incomplete blade history")
    with np.load(path / "fields.npz", allow_pickle=False) as d:
        x = d["points"]
        if d["step"][-1] != len(h):
            raise ValueError("expected final frame")
        moved = x + d["u"][-1]
        mid = np.array([moved[x[:, 2] == z].mean(axis=0) for z in np.unique(x[:, 2])])
    return h, mid, _label(config)


def _label(config):
    parts = [f"{config.get('cells_per_width', 8)}/b {config.get('bending', 'beam')}"]
    if config.get("box", "small") == "reference":
        parts.append("larger box")
    for axis, shift in zip("xyz", config.get("offset_dx", (0, 0, 0))):
        if shift:
            parts.append(rf"${shift:+g}\,\Delta {axis}$")
    return " · ".join(parts)


def plot(paths, dest):
    """Use SI sensors for the traces, average the actual corners for the last shape."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from tools.figures import BLUE, DARK, GOLD, PALE, RED, TEAL, _heading, _save, style

    if not 1 <= len(paths) <= 5:
        raise ValueError("expected one to five runs")
    style()
    inputs = [_input(Path(p)) for p in paths]
    stop = inputs[0][0]["time_widths"][-1]
    if stop < 20 or any(abs(h["time_widths"][-1] - stop) > 1e-6 for h, _, _ in inputs):
        raise ValueError("compare equal durations of at least twenty width transits")
    fig = plt.figure(figsize=(11.6, 7.3))
    grid = fig.add_gridspec(
        3,
        2,
        left=0.085,
        right=0.965,
        bottom=0.116,
        top=0.77,
        width_ratios=(1.9, 1),
        height_ratios=(1, 1, 1),
        wspace=0.23,
        hspace=0.23,
    )
    traces = [fig.add_subplot(grid[i, 0]) for i in range(3)]
    shape = fig.add_subplot(grid[:, 1])
    _heading(
        fig,
        "A flexible blade in a steady crossflow",
        "Re = 100   /   3-D flow, planar bending   /   dashed lines and cross mark the equilibrium reported by Tian et al.",
    )
    refs = (TARGET["CD"], TARGET["dx_over_b"] * 1000 * B, -TARGET["drop_over_b"] * 1000 * B)
    for i, (ax, ylabel, target) in enumerate(
        zip(traces, (r"Drag, $C_D$", r"$u_x$  (mm)", r"$u_z$  (mm)"), refs)
    ):
        ax.set_xlim(0, stop)
        ax.axvspan(stop - 10, stop, color=PALE, alpha=0.87, lw=0)
        ax.axhline(target, c=DARK, lw=1.3, ls=(0, (4, 3)), zorder=4)
        ax.set_ylabel(ylabel)
        if i < 2:
            ax.tick_params(axis="x", labelbottom=False)
    traces[-1].set_xlabel(r"Time, $tU/b$")
    palette = (BLUE, RED, TEAL, GOLD, "#79569d")
    handles = []

    for (h, mid, label), color in zip(inputs, palette):
        for ax, y in zip(traces, (h["drag_N"] / F0, h["tip_x_m"] * 1000, h["tip_z_m"] * 1000)):
            ax.plot(h["time_widths"], y, color=color, lw=1.15)
        shape.plot(1000 * mid[:, 0], 1000 * (mid[:, 2] + L / 2), color=color, lw=1.9)
        shape.plot(1000 * mid[-1, 0], 1000 * (mid[-1, 2] + L / 2), marker="o", color=color, ms=4)
        handles.append(Line2D([0], [0], color=color, label=label, lw=2.4))
    shape.plot(refs[1], 1000 * L + refs[2], marker="x", color=DARK, ms=8, mew=2, zorder=5)
    shape.plot([0, 0], [0, L * 1000], ls=":", lw=1.2, color="#8ea3ad")
    shape.set_aspect("equal", adjustable="box")
    shape.set(xlabel="Downstream  (mm)", ylabel="Height above clamp  (mm)")
    xmax = max(35, max(mid[:, 0].max() * 1000 + 2 for _, mid, _ in inputs))
    shape.set_xlim(-2, xmax)
    shape.set_ylim(-2, 52)
    shape.text(
        0.96,
        0.06,
        "Final centreline",
        ha="right",
        transform=shape.transAxes,
        color="#496579",
        fontsize=10,
    )
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.849),
        columnspacing=1.6,
        handlelength=2.4,
    )
    fig.text(
        0.06,
        0.029,
        "Shading marks the final ten width transits. Displacements are signed. Each history uses every accepted step.",
        color="#496579",
        fontsize=9.3,
    )
    _save(fig, Path(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.runs, args.out)


if __name__ == "__main__":
    main()
