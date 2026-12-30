"""Render periodic-span wake and forced-response diagnostics from a study."""

from __future__ import annotations

import numpy as np

from tools.figures import BLUE, DARK, TEAL, _heading, _save, plt, style


def plot(study, dest):
    style()
    cases = study["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.6))
    fig.subplots_adjust(left=0.082, right=0.966, bottom=0.092, top=0.785, wspace=0.28, hspace=0.59)
    _heading(
        fig,
        "The gust response depends on the grid and the wall",
        "Clamped NACA 0012   /   aspect ratio 2   /   Re = 40,000   /   37.5 Hz gust   /   last six cycles",
    )
    tip, lift, energy, spectra = axes.flat
    tip.set_title("Tip vibration at the forcing frequency", loc="left")
    lift.set_title("Exterior lift coefficient at 37.5 Hz", loc="left")
    energy.set_title("Wake energy outside the gust and trend", loc="left")
    spectra.set_title("Residual energy by spanwise frequency", loc="left")
    for ax in [tip, lift, energy]:
        ax.set_xlabel("Fluid cells per chord")
    tip.set_ylabel("Tip amplitude  (mm)")
    lift.set_ylabel("Lift amplitude")
    energy.set(ylabel="Fraction of fluctuation energy  (%)", ylim=(0, 102))
    spectra.set(xlabel="Spanwise cycles per chord", ylabel="Mode energy / U²")
    levels = set()
    shared = set()
    bywall = {}
    for prefix, name, color, marker in [("", "Diffuse", BLUE, "o"), ("sharp-", "Sharp", TEAL, "s")]:
        grouped = {}
        for rigid, style_line in [(False, "-"), (True, "--")]:
            tag = prefix + "rec-rad-" + ("rigid-" if rigid else "") + "gust-wake-"
            rows = {
                int(k[len(tag) :]): v
                for k, v in cases.items()
                if k.startswith(tag) and k[len(tag) :].isdigit()
            }
            grouped[rigid] = rows
            if not rows:
                continue
            n = sorted(rows)
            levels.update(n)
            q = [rows[i] for i in n]
            series = [row["response"] for row in q]
            style_args = dict(
                marker=marker,
                color=color,
                linestyle=style_line,
                markersize=6,
                markerfacecolor="white" if rigid else color,
                linewidth=1.7,
                label=name,
            )
            if not rigid:
                for i, b in zip(n, series):
                    ends = np.array(b["tip_z_m"]["half_amplitudes"]) * 1000
                    tip.vlines(i, min(ends), max(ends), color=color, alpha=0.4, lw=5)
                tip.plot(
                    n, [r["tip_z_m"]["forced"]["amplitude"] * 1000 for r in series], **style_args
                )
            lift.plot(n, [r["exterior_CL"]["forced"]["amplitude"] for r in series], **style_args)
            loc = [row["wake"]["stations"][1] for row in q]
            energy.plot(
                n,
                [100 * r["residual_energy_over_U2"] / r["fluctuation_energy_over_U2"] for r in loc],
                **style_args,
            )
        bywall[name] = (grouped, color, marker)
        shared = shared.intersection(grouped[False]) if prefix else set(grouped[False])
    if not shared:
        plt.close(fig)
        raise ValueError("figure needs at least one common flexible grid level")
    for ax in [tip, lift, energy]:
        ax.set_xticks(sorted(levels))
        ax.margins(x=0.055)
    tip.legend(loc="best")
    lift.plot([], [], color=DARK, label="Flexible", marker="o")
    lift.plot([], [], color=DARK, label="Rigid", marker="o", mfc="white", ls="--")
    handles, labels = lift.get_legend_handles_labels()
    lift.legend(handles[-2:], labels[-2:], loc="best")
    for name, (both, col, m) in bywall.items():
        for n in sorted({min(shared), max(shared)}):
            w = both[False][n]["wake"]
            s = w["stations"][1]
            e = np.array(s["residual_by_spanwise_mode_over_U2"])[1:]
            f = np.arange(1, len(e) + 1) / w["box_width_over_c"]
            spectra.loglog(
                f,
                e,
                color=col,
                lw=1.55,
                marker=m,
                markersize=3.5,
                ls=":" if n < max(shared) else "-",
                label=f"{name}, {n} cells",
            )
    spectra.legend(loc="best", ncol=2, fontsize=8.8)
    fig.text(
        0.082,
        0.843,
        "Vertical bars span the two three-cycle fits. Both wake panels sample x/c = 1.75. The spectrum omits mode zero and shows flexible wings.",
        color="#496579",
        fontsize=9.8,
    )
    _save(fig, dest)
