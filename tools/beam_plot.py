"""Visualize the amplitude test and tabulate each cantilever record from its audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.beam_example import CASE


def paired(study, base=CASE):
    """Require a matched perturbation pair and verify the plotted clock and extrema."""
    if not base.endswith("-small"):
        raise ValueError("choose a small-pulse member")
    key = base.removesuffix("-small") + "-one"
    a, b = (study["runs"][k] for k in (key, base))
    check = study["pulse_comparisons"][key + "/" + base]
    peak = a["case"]["gust_amplitude_m_s"]
    if (
        a["case"] != dict(b["case"], gust_amplitude_m_s=peak)
        or check["scale"] != peak / b["case"]["gust_amplitude_m_s"]
    ):
        raise ValueError("expected matched inputs differing only in pulse amplitude")
    for r in (a, b):
        t = np.asarray(r["trace"]["time_s"])
        if not (
            r["status"] == "complete"
            and 0 < t[0] <= r["dt_s"] * 1.000001
            and np.all(np.diff(t) > 0)
            and abs(t[-1] - 1.5) < r["dt_s"]
        ):
            raise ValueError("invalid release clock")
        for field, stat in (
            ("tip_z_m", "peak_tip_m"),
            ("twist_deg", "peak_twist_deg"),
            ("max_rotation_rad", "max_rotation_rad"),
        ):
            if not np.isclose(
                max(abs(np.asarray(r["trace"][field]))), r["summary"][stat], rtol=1e-11, atol=1e-15
            ):
                raise ValueError("curve does not reproduce the audited peak")
        if not np.isclose(
            max(r["trace"]["mechanical_J"]),
            r["consistency"]["peak_energy_J"],
            rtol=1e-11,
            atol=1e-20,
        ):
            raise ValueError("curve does not reproduce the energy peak")
    return a, b, check


def _num(z, spec):
    return "—" if z is None else format(z, spec).replace("-", "−")


def table(study):
    rows = [
        "| Wall | Cells/chord | Speed (m/s) | Pulse (m/s) | Peak tip (mm) | Peak twist (°) | First >0.05 rad (s) | Twist (Hz) | Rate (s⁻¹) | Residual |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def order(item):
        cfg = item[1]["case"]
        return (cfg["cells_per_chord"], cfg["speed_m_s"], -cfg["gust_amplitude_m_s"], item[0])

    for _, r in sorted(study["runs"].items(), key=order):
        cfg = r["case"]
        wall = {"sharp": "Sharp", "roma": "Roma", "bao5": "Bao 5"}[
            "sharp" if cfg.get("wall") == "sharp" else cfg.get("marker_kernel", "roma")
        ]
        pulse = cfg["gust_amplitude_m_s"]
        values = [
            wall,
            str(cfg["cells_per_chord"]),
            _num(cfg["speed_m_s"], ".3f"),
            _num(pulse, "g"),
        ]
        if r["status"] != "complete":
            values += ["—"] * 5 + [r["reason"] + " after " + str(r["accepted_steps"])]
        else:
            d = r["diagnostics"]["rotation_check"]
            f = r["windows"][0]["fits"]["twist_deg"] if pulse else None
            values += [
                _num(1000 * r["summary"]["peak_tip_m"], ".4g"),
                _num(r["summary"]["peak_twist_deg"], ".4g"),
                _num(d["first_above_s"], ".3f"),
            ]
            if f:
                values += [
                    _num(f["frequency_Hz"], ".3f"),
                    _num(f["growth_per_s"], "+.3f"),
                    _num(f["relative_fit_error"], ".1%") + ("" if f["descriptive"] else " †"),
                ]
            else:
                values += ["—"] * 3
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def render(study, out, case=CASE):
    from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

    big, small, check = paired(study, case)
    cfg = big["case"]
    fac = check["scale"]
    style()
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.25))
    fig.subplots_adjust(left=0.09, right=0.966, top=0.806, bottom=0.145, wspace=0.23, hspace=0.55)
    _heading(
        fig,
        "Does the response scale with the inlet pulse?",
        f"Equivalent cantilever   ·   {cfg['speed_m_s']:g} m/s   ·   {cfg['cells_per_chord']} cells per chord   ·   pulse ends at 0.125 s   ·   linear beam",
    )
    a, b, c, d = ax.flat
    a.set_title("Quarter-chord tip displacement", loc="left")
    b.set_title("Twist about the span axis", loc="left")
    c.set_title("Maximum rotation along the span", loc="left")
    d.set_title("Mechanical energy of the beam", loc="left")
    for panel in (a, b):
        panel.set(xlim=(0, 0.8), xlabel="Time (s)")
        panel.axhline(0, color="#9fb2bc", lw=0.8)
        panel.axvspan(0, 0.125, color="#e9eff3")
    a.set_ylabel("Tip height (mm)")
    b.set_ylabel("Nose-up twist (°)")
    for panel in (c, d):
        panel.set(xlim=(0, 1.5), yscale="log", xlabel="Time (s)")
        panel.axvspan(0, 0.125, color="#e9eff3")
    c.set(ylim=(1e-5, 1.8e2), ylabel="Rotation (°)")
    d.set(ylim=(1e-11, 1e2), ylabel="Kinetic + elastic energy (J)")
    for row, color, ls, gain in ((big, BLUE, "-", 1), (small, TEAL, "--", fac)):
        x = {k: np.asarray(z) for k, z in row["trace"].items()}
        t = x["time_s"]
        amplitude = row["case"]["gust_amplitude_m_s"]
        label = f"{amplitude:g} m/s"
        suffix = f" × {gain:g}" if gain > 1 else ""
        early = t <= 0.8 + 1e-12
        a.plot(t[early], x["tip_z_m"][early] * 1e3 * gain, ls, color=color, label=label + suffix)
        b.plot(t[early], x["twist_deg"][early] * gain, ls, color=color, label=label + suffix)
        j = t >= 0.025
        c.plot(t[j], np.rad2deg(x["max_rotation_rad"][j]), ls, color=color, label=label, lw=1.4)
        d.plot(t[j], x["mechanical_J"][j], ls, color=color, label=label, lw=1.6)
    a.legend(loc="upper left", fontsize=9)
    d.legend(loc="upper left", fontsize=9)
    c.axhline(np.rad2deg(0.05), color=RED, ls=":", lw=1.5)
    c.text(0.025, 5.4, "0.05 rad", color=RED, fontsize=9)
    fig.text(
        0.05,
        0.042,
        "Only the top panels rescale the smaller response. The lower panels show the actual amplitudes. The shaded band marks the pulse.",
        color=DARK,
        fontsize=9.4,
    )
    _save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--plot", type=Path)
    p.add_argument("--case", default=CASE)
    p.add_argument("--update", type=Path)
    a = p.parse_args()
    study = json.loads(a.study.read_text())
    text = table(study)
    if a.plot:
        render(study, a.plot, a.case)
    if a.update:
        old = a.update.read_text()
        start, end = "<!-- beam-study -->", "<!-- /beam-study -->"
        if old.count(start) != 1 or old.count(end) != 1 or old.index(start) >= old.index(end):
            p.error("expected a single marked comparison table")
        a.update.write_text(
            old[: old.index(start) + len(start)] + "\n" + text + "\n" + old[old.index(end) :]
        )
    else:
        print(text)


if __name__ == "__main__":
    main()
