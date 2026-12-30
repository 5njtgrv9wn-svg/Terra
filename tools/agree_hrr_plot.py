"""Matched startup and tunnel diagnostics for the AGREE stress-blend pair."""

from __future__ import annotations

import numpy as np

from tools import agree_data as ag
from tools.agree_plot import INK, MUTED

STYLES = {"wale": ("WALE", "#AC4920"), "defect": ("WALE with blend", "#006F78")}


def blocks(values, n=100, *, second=False):
    """RMS of each full block, differencing only inside blocks when requested."""
    data = values[: len(values) // n * n].reshape(-1, n)
    if second:
        data = np.diff(data, axis=1, n=2) / 4
    return np.arange(1, len(data) + 1) * n, np.mean(data**2, axis=1) ** 0.5


def describe(case):
    if case["status"] == "stopped":
        return f"stopped at step {case['rejection']['first_rejected_step']:,}"
    if case["status"] == "tunnel_failed":
        return "completed, tunnel check failed"
    if case["status"] == "scored":
        return f"passed tunnel checks, {case['work']['mean_closed_J']:+.3f} J per cycle"
    raise ValueError("unknown status")


def render(summary, paired, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), facecolor="white")
    fig.subplots_adjust(top=0.805, bottom=0.16, left=0.085, right=0.966, hspace=0.62, wspace=0.23)
    fig.text(
        0.082,
        0.937,
        "AGREE v2     /     Does blending the stress change stability?",
        size=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.082,
        0.897,
        "NACA 64-418     •     One span plane     •     40 cells per chord     •     Same angle history and mesh",
        size=10.5,
        color=MUTED,
    )
    left, right = axes[0]
    activation, mirror = axes[1]
    dt = summary["dt_s"]
    common = min(v["accepted"] for v in summary["cases"].values())
    end = max(v["accepted"] for v in summary["cases"].values())
    for ax, label in zip(
        axes.flat,
        (
            "Peak sampled lattice Mach",
            r"Moment coefficient   •   RMS of $\Delta^2 C_{M,e}/4$",
            "Blend weight at interior fluid sites",
            r"RMS difference between reflected $C_{M,e}$ values",
        ),
    ):
        stop = common if ax in axes[0] else end
        ax.set_title(label, loc="left", fontsize=11, weight="bold", color=INK, pad=11)
        ax.set_xlabel("Time from start (s)", color=MUTED, size=9.2)
        ax.set_xlim(0, stop * dt * 1.015)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C9D4DA")
        ax.grid(axis="y", color="#E1E9ED", lw=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", colors=MUTED, labelsize=8.5, length=2, pad=4)
        if ax != left:
            ax.set_yscale("log")
        if stop > summary["hold"]:
            ax.axvline(summary["hold"] * dt, color=MUTED, lw=0.8, ls=":")
        score = summary["hold"] + 3 * summary["period"]
        if stop > score:
            ax.axvspan(score * dt, stop * dt, color="#E5F2F2", zorder=0)
    left.axhline(np.sqrt(3) * 0.2, color=MUTED, lw=0.75, ls="--")
    left.set_ylim(0, 0.395)
    left.text(
        0.01, 0.90, "Predictor speed limit", color=MUTED, fontsize=8.5, transform=left.transAxes
    )
    for x, (mode, (label, color)) in zip((0.082, 0.57), STYLES.items()):
        _, h, fields = paired[mode]
        case = summary["cases"][mode]
        fig.text(x, 0.857, f"{label}   •   {describe(case)}", size=9.2, color=color, weight="bold")
        keep = fields["step"] <= common
        left.plot(
            fields["step"][keep] * dt,
            fields["max_lattice_Mach"][keep],
            color=color,
            label=label,
            lw=1.1,
        )
        t, values = blocks(h["CM_ea"][:common], second=True)
        right.plot(dt * t, values, color=color, lw=1.1)
        t, values = blocks(h["mirror_dCM"])
        mirror.plot(dt * t, values, color=color, lw=1.1)
    beta = paired["defect"][2]
    for name, label, color in (
        ("beta_max", "Maximum", "#6C50A3"),
        ("beta_mean", "Spatial mean", "#006F78"),
    ):
        activation.plot(beta["step"] * dt, beta[name], label=label, lw=1.05, color=color)
    activation.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor="linecolor")
    fig.text(
        0.082,
        0.073,
        "Top panels use the shared accepted interval. Dotted lines mark the end of the hold. "
        "Shading marks any overlap with cycles 4–9.",
        color=MUTED,
        size=9,
    )
    fig.text(
        0.082,
        0.038,
        "Adapted from D. Gkiolas & M. Manolesos (2026), AGREE v2"
        f"    •    doi.org/{ag.DOI}    •    CC BY 4.0   creativecommons.org/licenses/by/4.0/",
        color=MUTED,
        size=8.5,
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
