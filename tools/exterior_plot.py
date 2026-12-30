"""Render the free-release wall and closure comparisons from audited records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.exterior_study import MODELS, matrix

NAMES = {"roma": "Roma", "bao5": "Bao 5", "sharp": "Sharp"}


def group(data):
    """Check all six cases belong to each requested combination of speed and spacing."""
    sets = {}
    for key, row in data["runs"].items():
        s = row["settings"]
        n, u = s["cells_per_chord"], s["speed_m_s"]
        if "grid_origins_dx" in s:
            continue
        model = "sharp" if s.get("wall") == "sharp" else s.get("marker_kernel", "roma")
        if s.get("sgs") == "wale":
            model += "-wale"
        label, cfg, _ = next(matrix([n], [u], [model]))
        if key != label or cfg != s:
            raise ValueError("mismatched physical settings")
        if row["status"] == "complete":
            x = row["spectra"]["CD"]
            if not np.isclose(row["mean_CD"], x["mean"], atol=1e-13, rtol=1e-10):
                raise ValueError("inconsistent drag")
            hi = x["rms_above_80pct_Nyquist"]
            if not 0 <= hi <= x["rms"] * (1 + 1e-10) + 1e-15:
                raise ValueError("inconsistent high band")
            share = x["variance_share_above_80pct_Nyquist"]
            if x["rms"] > 1e-12 and (share is None or not np.isclose((hi / x["rms"]) ** 2, share)):
                raise ValueError("inconsistent variance share")
        elif row["status"] != "failed" or "fit" in row:
            raise ValueError("only complete records have fitted rates")
        sets.setdefault((n, u), {})[model] = row
    if not sets or any(set(v) != set(MODELS) for v in sets.values()):
        raise ValueError("need a full set of six models for each grid and speed")
    return dict(sorted(sets.items()))


def _name(key):
    return NAMES[key.split("-")[0]] + " · " + ("WALE" if key.endswith("-wale") else "Smag.")


def _value(x, fmt):
    if x is None:
        return "—"
    if not np.isfinite(x):
        raise ValueError("nonfinite statistic")
    return format(x, fmt).replace("-", "−")


def table(data):
    lines = [
        "| Cells/chord | Speed (m/s) | Wall and closure | Pitch (Hz) | Pitch rate (s⁻¹) | Energy rate (s⁻¹) | Mean drag coefficient | High band of drag variance | Result |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for (n, u), rows in group(data).items():
        for k in MODELS:
            r = rows[k]
            if r["status"] == "failed":
                values = ["—"] * 5 + [f"{r['reason']} at {r['accepted']:,} steps"]
            else:
                p = r["fit"]["windows"]["full"]["pitch"] or {}
                share = r["spectra"]["CD"]["variance_share_above_80pct_Nyquist"]
                values = [
                    _value(p.get("frequency_Hz"), ".2f"),
                    _value(p.get("growth_per_s"), "+.3f"),
                    _value(r["budget"]["energy_rate_per_s"], "+.3f"),
                    _value(r["mean_CD"], ".4f"),
                    _value(share, ".5%" if share and share < 1e-5 else ".3%"),
                    r["fit"]["direction"],
                ]
            lines.append("| " + " | ".join([str(n), f"{u:g}", _name(k), *values]) + " |")
    return "\n".join(lines)


def render(data, out):
    from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

    sets = group(data)
    style()
    count = len(sets)
    height = 2.9 * count + 2.25
    fig, ax = plt.subplots(count, 2, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(
        top=1 - 1.42 / height,
        bottom=0.94 / height,
        left=0.183,
        right=0.946,
        hspace=0.61,
        wspace=0.30,
    )
    # The title occupies a fixed physical height across one or several grid levels.
    if count == 1:
        _heading(
            fig,
            "Wall treatment and subgrid viscosity",
            "Spring-supported wing   ·   0.30–1.00 s after startup   ·   common gust and time step at each speed and grid",
        )
    else:
        fig.text(
            0.05,
            1 - 0.33 / height,
            "Wall treatment and subgrid viscosity",
            fontsize=18,
            fontweight="bold",
        )
        fig.text(
            0.05,
            1 - 0.62 / height,
            "Spring-supported wing   ·   0.30–1.00 s after startup   ·   common gust and time step at each speed and grid",
            color="#496579",
        )
    colors = [TEAL, BLUE, RED] * 2
    for ((n, u), rows), (a, b) in zip(sets.items(), ax):
        a.set_title(f"Pitch rate at {u:g} m/s  ·  {n} cells per chord", loc="left", fontsize=11)
        b.set_title("High-frequency drag fluctuations", loc="left", fontsize=11)
        a.set_yticks(range(6), [_name(k) for k in MODELS], fontsize=9.7)
        b.set_yticks(range(6), [""] * 6)
        for panel in (a, b):
            panel.set_ylim(5.6, -0.6)
            panel.axhline(2.5, color="#adbec8", lw=1)
        a.axvline(0, color=DARK, ls="--", lw=1)
        b.set_xscale("log")
        for i, (k, color) in enumerate(zip(MODELS, colors)):
            r = rows[k]
            if r["status"] == "failed":
                for panel in (a, b):
                    panel.text(
                        0.55,
                        i,
                        f"Stopped after {r['accepted']:,} steps",
                        transform=panel.get_yaxis_transform(),
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="#5a6977",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
                    )
                continue
            fit = r["fit"]["windows"]["full"]["pitch"]
            if fit:
                x = fit["growth_per_s"]
                a.hlines(i, 0, x, color=color, lw=2)
                a.plot(
                    x,
                    i,
                    "o",
                    mew=1.6,
                    ms=7,
                    color=color,
                    mfc="white" if r["fit"]["direction"] == "uncertain" else color,
                )
            else:
                a.text(0.6, i, "No fit", transform=a.get_yaxis_transform(), va="center", fontsize=9)
            spectrum = r["spectra"]["CD"]
            x = spectrum["rms_above_80pct_Nyquist"]
            if x > 0:
                b.plot(x, i, "o", color=color, ms=7)
            else:
                b.text(0.25, i, "No variation", transform=b.get_yaxis_transform(), va="center")
        a.set_xlabel("Pitch growth rate (s⁻¹)")
        b.set_xlabel("Drag coefficient RMS, upper fifth of the sampled band")
        a.margins(x=0.10)
        b.margins(x=0.09)
    fig.text(
        0.05,
        0.145 / height,
        "Hollow circles mark uncertain pitch fits. High-band RMS uses the native force history, including every accepted step.",
        color="#496579",
        fontsize=9.6,
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--plot", type=Path)
    p.add_argument("--update", type=Path, help="refresh only the marked comparison table")
    a = p.parse_args()
    data = json.loads(a.study.read_text())
    text = table(data)
    if a.plot:
        render(data, a.plot)
    if a.update:
        old = a.update.read_text()
        start, end = "<!-- exterior-models -->", "<!-- /exterior-models -->"
        if old.count(start) != 1 or old.count(end) != 1 or old.index(start) >= old.index(end):
            p.error("expected one marked comparison table")
        a.update.write_text(
            old[: old.index(start) + len(start)] + "\n" + text + "\n" + old[old.index(end) :]
        )
    else:
        print(text)


if __name__ == "__main__":
    main()
