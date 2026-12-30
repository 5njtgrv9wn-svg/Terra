"""Steady-inlet summary. Draw a trace from the first run and include every matched grid."""

from __future__ import annotations

import numpy as np

from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style


def plot(data, path):
    cases = data["items"]
    pairs = [
        k for k in data["comparisons"] if len(k.split("-")) == 2 and k.split("-")[-1].isdigit()
    ]
    if not pairs:
        raise ValueError("a figure needs at least one flexible and rigid pair")
    style()
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.7))
    fig.subplots_adjust(left=0.084, right=0.955, bottom=0.111, top=0.806, wspace=0.26, hspace=0.58)
    _heading(
        fig,
        "Wing vibration after the inlet settles",
        "Clamped NACA 0012   /   aspect ratio 2   /   14° incidence   /   Re = 40,000   /   constant 7.5 m/s after startup",
    )
    key = "diffuse-16" if "diffuse-16" in pairs else pairs[0]
    wall, n = key.split("-")
    base, fixed = cases[key], cases[key + "-rigid"]
    trace, spectrum, size, frequency = axes.flat
    trace.set_title(f"Load and response   ·   {wall} wall, {n} cells per chord", loc="left")
    trace.set(xlabel="Time  (s)", ylabel="Deviation / late RMS")
    time = np.asarray(base["trace"]["time_s"])
    for k, text, color in [("CL", "Lift", DARK), ("tip_z_m", "Tip", TEAL)]:
        y = np.array(base["trace"][k])
        std = base["peaks"][k]["std"]
        if std:
            trace.plot(time, (y - y.mean()) / std, label=text, color=color, lw=1.65)
    trace.set_xlim(time[0], time[-1])
    trace.margins(y=0.27)
    trace.legend(ncol=2, loc="upper left")
    spectrum.set_title("Normalized spectra on the same grid", loc="left")
    spectrum.set(
        xlabel="Frequency  (Hz)", ylabel="Hann amplitude / peak", xlim=(0, 130), ylim=(0, 1.19)
    )
    for c, k, text, color, ls in [
        (fixed, "CL", "Rigid lift", RED, "--"),
        (base, "CL", "Moving lift", DARK, "-"),
        (base, "tip_z_m", "Tip", TEAL, ":"),
    ]:
        a = np.asarray(c["spectrum"][k])
        if a.max() > 0:
            spectrum.plot(
                c["spectrum"]["frequency_Hz"], a / a.max(), label=text, color=color, ls=ls, lw=2
            )
    spectrum.legend(ncol=3, loc="upper left", columnspacing=1.15)
    size.set_title("Tip vibration across grids", loc="left")
    size.set(xlabel="Fluid cells per chord", ylabel="Tip RMS about late mean  (mm)")
    frequency.set_title("Independent lift and tip peaks", loc="left")
    frequency.set(xlabel="Fluid cells per chord", ylabel="Fitted frequency  (Hz)")
    levels = sorted(set(int(k.split("-")[1]) for k in pairs))
    for wall, color, marker in [("diffuse", BLUE, "o"), ("sharp", TEAL, "s")]:
        x = [i for i in levels if f"{wall}-{i}" in pairs]
        if not x:
            continue
        rows = [cases[f"{wall}-{i}"] for i in x]
        for i, d in zip(x, rows):
            ends = 1e3 * np.array([p["std"] for p in d["halves"]["tip_z_m"]])
            size.vlines(i, min(ends), max(ends), lw=7, alpha=0.32, color=color)
        size.plot(
            x,
            [1e3 * r["peaks"]["tip_z_m"]["std"] for r in rows],
            marker=marker,
            color=color,
            label=wall.capitalize(),
            markersize=6,
        )
        for suffix, k, name, ls, m in [
            ("", "tip_z_m", "tip", "-", marker),
            ("-rigid", "CL", "rigid lift", "--", "^"),
        ]:
            fits = [cases[f"{wall}-{i}{suffix}"]["peaks"][k]["fit"] for i in x]
            freq = [v["frequency_Hz"] if v else np.nan for v in fits]
            frequency.plot(
                x,
                freq,
                label=wall.capitalize() + " " + name,
                ls=ls,
                marker=m,
                mfc="white" if suffix else color,
                color=color,
                markersize=6,
            )
    for ax in [size, frequency]:
        spacing = max(2, 0.1 * (levels[-1] - levels[0]))
        ax.set_xlim(levels[0] - spacing, levels[-1] + spacing)
        ax.set_xticks(levels)
        ax.margins(y=0.26)
        if ax is size:
            ax.set_ylim(0, max(1e-9, ax.dataLim.ymax * 1.35))
        ax.legend(ncol=2, loc="best", fontsize=9, columnspacing=1.0)
    fig.text(
        0.066,
        0.028,
        "Late window = second half of the record. Shaded bars show the two quarter-window RMS values. "
        "The dry fundamental is " + f"{base['dry_Hz']:.2f} Hz.",
        color="#496579",
        fontsize=10,
    )
    _save(fig, path)
