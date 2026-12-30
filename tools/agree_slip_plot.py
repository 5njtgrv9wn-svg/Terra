"""Compare the mirrored estimate with enforced specular walls on AGREE."""

from __future__ import annotations

from tools import agree_data as ag
from tools.agree_plot import INK, MUTED, _loop

COLORS = {40: "#006F78", 80: "#7554AB"}


def render(summary, ref, curves, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.7))
    fig.subplots_adjust(top=0.855, bottom=0.142, left=0.078, right=0.975, hspace=0.59, wspace=0.22)
    fig.text(
        0.078,
        0.945,
        "AGREE v2     /     Enforcing slip at the tunnel walls",
        fontsize=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.078,
        0.903,
        "One span plane     •     Prescribed pitch at 3.5 Hz     •     Original mirrored domain above, explicit reflection below",
        color=MUTED,
        fontsize=10.5,
    )
    title = dict(loc="left", fontsize=11, color=INK, weight="bold", pad=10)
    leak, mismatch, loop, work = axes.ravel()
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.8, color="#DFE8EC")
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=9, colors=MUTED)
        for loc in ("bottom", "left"):
            ax.spines[loc].set_color("#CFDCE3")
    leak.set_title("Wall-normal speed / inflow speed     •     RMS", **title)
    mismatch.set_title("Mirrored moment difference     •     RMS coefficient", **title)
    for ax in (leak, mismatch):
        ax.axhline(0.01, color="#AB4920", lw=1.2, ls="--")
        ax.text(-0.93, 0.017, "Limit 0.01", color="#AB4920", fontsize=8.6)
        ax.axvspan(3.5, 9.5, color="#F1F5FA", zorder=-2)
        ax.set_xlim(-1.5, 9.5)
        ax.set_ylim(1e-12, 1.2)
        ax.set_yscale("log")
        ax.set_xticks(range(-1, 10), ["Ramp", "Hold", *map(str, range(1, 10))])
        ax.set_xlabel("Inlet startup and pitching cycles", color=MUTED)
        ax.text(6.5, 3e-12, "Scored cycles", ha="center", fontsize=8.6, color=MUTED)
    loop.set_title("Single foil     /     Elastic-axis moment", **title)
    loop.set_xlabel("Pitch angle (degrees)", color=MUTED)
    loop.set_ylabel("Moment coefficient", color=MUTED)
    _loop(loop, ref.angle, ref.cm, INK, "Inferred from motion")
    work.set_title("Single foil     /     Fluid work per cycle, J over 1.37 m", **title)
    target = summary["inferred_work_J"]
    work.axhline(target, color=INK, lw=1.3)
    work.text(
        0.025,
        target,
        f"Inferred loop   {target:+.3f} J",
        color=INK,
        transform=work.get_yaxis_transform(),
        va="bottom",
        fontsize=9,
    )
    work.set_xticks(range(1, 7))
    work.set_xlabel("Scored cycle", color=MUTED)
    for ax in (loop, work):
        ax.axhline(0, color="#94A7B3", lw=0.9)
    for n, item in summary["cases"].items():
        color = COLORS[n]
        mark = "s" if n == 40 else "^"
        windows = item["mirrored"]["windows"]
        for ax, key in ((leak, "rms_wall_normal_over_U"), (mismatch, "rms_delta_CM")):
            ax.plot(
                range(-1, 10),
                [w[key] for w in windows],
                markersize=4.5,
                lw=1.5,
                marker=mark,
                color=color,
                label=f"{n}/c",
            )
        if not item["slip_checks"]["pass_numerics"]:
            raise ValueError("slip calculation failed a numerical guard")
        angle, cm = curves[n]
        _loop(loop, angle, cm.mean(axis=0), color, f"{n}/c")
        orbit = item["orbit"]
        work.plot(
            range(1, 7),
            orbit["closed_J"],
            color=color,
            lw=1.4,
            marker=mark,
            markersize=5,
            label=f"{n}/c mean   {orbit['mean_closed_J']:+.3f} J",
        )
    for ax in (leak, mismatch):
        ax.legend(frameon=False, fontsize=9, loc="center left", labelcolor="linecolor")
    loop.legend(frameon=False, fontsize=8.8, loc="best", labelcolor="linecolor")
    work.margins(y=0.19)
    work.legend(frameon=False, fontsize=8.8, loc="lower right", labelcolor="linecolor")
    fig.text(
        0.078,
        0.068,
        "The top panels show diagnostic windows. "
        "The acceptance limits apply to the full shaded interval, pitched cycles 4–9.",
        color=MUTED,
        fontsize=9.1,
    )
    fig.text(
        0.078,
        0.034,
        "Adapted from D. Gkiolas & M. Manolesos (2026), AGREE v2"
        f"    •    doi.org/{ag.DOI}    •    CC BY 4.0   creativecommons.org/licenses/by/4.0/",
        color=MUTED,
        fontsize=8.6,
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
