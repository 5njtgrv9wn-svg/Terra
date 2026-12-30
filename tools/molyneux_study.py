"""Parameter sweep for the rectangular, unswept ARC R&M 2796 cantilever.

Run from the repository root with python -m tools.molyneux_study --out PATH.
The predictor uses input dimensions and numerical controls only. Attach the
reported speed and resonance data after the calculations.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy import linalg, signal

from terra.cantilever_flutter import (
    Beam,
    hermite,
    neutral_mode,
    neutral_scan,
    unstable_count,
)
from terra.flutter import cantilever_shapes
from terra.output import save_json, sha256
from terra.response import envelope
from tools.vortex_spectrum import spectrum

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases/molyneux.json"
FT, LB, GRAVITY = 0.3048, 0.45359237, 9.80665
TAU = 2 * np.pi


def model(data, axis, radius):
    """Translate the report's ft, lbm/ft and lbf ft/rad at the test station."""
    span = data["span_ft"] * FT
    chord = data["chord_ft"] * FT
    elastic = data["axis_over_c"]
    return Beam.from_station(
        span=span,
        chord=chord,
        axis=elastic * chord,
        offset=(axis - elastic) * chord,
        radius=radius * chord,
        line_mass=data["mass_lbm_per_ft"] * LB / FT,
        station=data["station_over_span"] * span,
        bending=data["bending_lbf_ft_per_rad"] * LB * GRAVITY * FT,
        torsion=data["torsion_lbf_ft_per_rad"] * LB * GRAVITY * FT,
    )


def dry(beam, station_fraction, count, cells=80, modes=3):
    """Check the station stiffness, dry shapes and a separately assembled FE beam."""
    strips = beam.strips(count)
    eig, basis = linalg.eigh(strips.K, strips.dry_M)
    eig, basis = eig[:modes], basis[:, :modes]
    freq = np.sqrt(eig) / TAU
    energy = np.diag(basis[:count].T @ strips.K[:count, :count] @ basis[:count]) / eig
    mass, stiff = hermite(beam, cells)
    vals, nodal = linalg.eigh(stiff, mass)
    station = int(round(station_fraction * cells))
    if not np.isclose(station, station_fraction * cells) or not 1 <= station <= cells:
        raise ValueError("FE mesh must have a node at the load station")
    rows = [3 * (station - 1), 3 * (station - 1) + 2]
    du = linalg.solve(stiff, np.eye(len(mass))[:, rows], assume_a="pos")
    y = station_fraction * beam.span
    z = np.linspace(0, 1, cells + 1)[1:]
    h, p = cantilever_shapes(z, count, beam.span)[:2]
    h, p = strips.b * (h @ basis), p @ basis

    # Nodal mass-axis displacements and radius-scaled angles. Use half
    # quadrature weight at the free end. Both models vanish at the clamp.
    def sampled(a, b):
        v = np.vstack((a + beam.offset * b, beam.radius * b))
        v[[cells - 1, -1]] /= np.sqrt(2)
        return v / np.linalg.norm(v, axis=0)

    fe = sampled(nodal[::3, :modes], nodal[2::3, :modes])
    mac = (sampled(h, p).T @ fe) ** 2
    roots = []
    for values in h.T:
        indices = np.flatnonzero(values[:-1] * values[1:] < 0)
        left = values[indices]
        roots.append((z[indices] + left / (left - values[indices + 1]) / cells).tolist())
    return dict(
        frequency_Hz=freq,
        bending_elastic_fractions=energy,
        tip_twist_rad_per_0p1_ft_down=p[-1] * (0.1 * FT) / h[-1],
        spar_nodes_over_span=roots,
        hermite_cells=cells,
        hermite_frequency_Hz=np.sqrt(vals[:modes]) / TAU,
        nodal_mode_assurance=mac,
        station_over_span=station_fraction,
        recovered_bending_Nm_per_rad=y * y / du[rows[0], 0],
        recovered_torsion_Nm_per_rad=1 / du[rows[1], 1],
    )


def onset(wing, controls):
    """Screen candidate crossings before divergence without using the test data."""
    lo, hi, points = controls["k_scan"]
    max_speed = wing.divergence()
    if max_speed is None:
        raise ArithmeticError("expected a finite divergence speed for this study")
    coarse = neutral_scan(wing, np.geomspace(lo, hi, points), max_speed=max_speed)
    fine = neutral_scan(wing, np.geomspace(lo, hi, 2 * points - 1), max_speed=max_speed)
    if (
        not fine
        or len(coarse) != len(fine)
        or any(
            not np.allclose([x.speed_m_s, x.omega_rad_s], [y.speed_m_s, y.omega_rad_s], rtol=1e-7)
            for x, y in zip(coarse, fine)
        )
    ):
        raise ArithmeticError("resolve the reduced-frequency scan")
    return fine


def _crossing(wing, pole):
    u = pole.speed_m_s
    growth = [wing.pole(u * q, pole.omega_rad_s).growth_per_s for q in (0.99, 1.01)]
    if not growth[0] < 0 < growth[1]:
        raise ArithmeticError("unexpected crossing direction")
    return dict(
        **asdict(pole),
        frequency_Hz=pole.omega_rad_s / TAU,
        divergence_m_s=wing.divergence(),
        growth_99_101_percent_per_s=growth,
    )


def direct_check(beam, controls):
    """Compute a full-state transition matrix on a small grid."""
    grid = {**controls["reference"], **controls["direct"]}
    wing = beam.wing(**grid)
    p = onset(wing, controls)[0]
    factors = sorted([*controls["speed_ratios"], 1.0])
    direct = []
    for ratio in factors:
        out = spectrum(wing, ratio * p.speed_m_s)
        first = out.pop("leading")[0]
        direct.append(dict(**out, ratio=ratio, leading=first))
    i = factors.index(1.0)
    lead = direct[i]["leading"]
    if abs(lead["growth_per_s"]) > 1e-7 or abs(lead["omega_rad_s"] - p.omega_rad_s) > 1e-7:
        raise ArithmeticError("leading eigenvalue disagrees with neutral pole")
    return dict(grid=grid, crossing=_crossing(wing, p), transition=direct)


def sensitivity(beam, settings, crossing, *, compact=False):
    """Vary one family at a time, continuing the same root from the reference."""
    options = dict(
        coarse=dict(m=6, n=12, wake_chords=10),
        fine=dict(m=18, n=36, wake_chords=30),
        chord8=dict(m=8),
        chord16=dict(m=16),
        span16=dict(n=16),
        span32=dict(n=32),
        wake10=dict(wake_chords=10),
        wake40=dict(wake_chords=40),
        modes2=dict(count=2),
        modes6=dict(count=6),
        root_flip=dict(mirror=not settings["mirror"]),
        upright=dict(compression_g=GRAVITY),
        damping005=dict(damping=0.005),
        damping010=dict(damping=0.010),
        air115=dict(rho=1.15),
        air130=dict(rho=1.30),
        stiffness_low=dict(EI=0.96 * beam.EI, GJ=0.96 * beam.GJ),
        stiffness_high=dict(EI=1.04 * beam.EI, GJ=1.04 * beam.GJ),
        torsion_low=dict(GJ=0.96 * beam.GJ),
        torsion_high=dict(GJ=1.04 * beam.GJ),
    )
    out = {}
    for label, changes in options.items():
        if compact and label not in ("coarse", "fine", "modes2", "modes6", "root_flip", "wake40"):
            continue
        solid = {k: v for k, v in changes.items() if k in ("EI", "GJ", "compression_g")}
        fluid = {k: v for k, v in changes.items() if k not in solid}
        w = replace(beam, **solid).wing(**{**settings, **fluid})
        p = w.neutral(crossing.speed_m_s, crossing.omega_rad_s)
        out[label] = dict(changes=changes, **_crossing(w, p))
    return out


def release(wing, crossing, controls, ratio):
    """Compare time-domain pitch and flexure with the pole and check transferred work."""
    u = ratio * crossing.speed_m_s
    pole = wing.pole(u, crossing.omega_rad_s)
    angle = controls["incidence_deg"]
    data = wing.release(u, controls["duration_s"], angle)
    t = data["time_s"]
    h, p = data["tip_down_m"], data["tip_pitch_rad"]
    kin = data["elastic_J"] + data["kinetic_J"]
    force = data["generalized_force"]
    sample = np.unique(np.r_[0, 1, 2, np.linspace(3, len(t) - 1, 11, dtype=int)])
    _, dp, projected = wing.panels(data, sample, u, angle)
    g = wing.grid

    def norm(a):
        return np.max(abs(a * wing.scale))

    fits = []
    for start in controls["fit_starts_s"]:
        ix = t >= start
        fits.append(dict(start_s=start, tip=envelope(t[ix], h[ix]), pitch=envelope(t[ix], p[ix])))
    # Positive peaks are for the figure only. Fit using every accepted sample.
    peaks = signal.find_peaks(h, distance=0.75 * TAU / (pole.omega_rad_s * t[1]))[0]
    peaks = peaks[h[peaks] > 0]
    return dict(
        ratio=ratio,
        **asdict(pole),
        frequency_Hz=pole.omega_rad_s / TAU,
        dt_s=t[1],
        steps=len(t) - 1,
        max_tip_m=np.max(abs(h)),
        max_pitch_deg=np.rad2deg(np.max(abs(p))),
        fits=fits,
        initial_energy_J=kin[0],
        final_energy_J=kin[-1],
        work_J=np.sum(data["work_J"]),
        loss_J=np.sum(data["damping_J"]),
        relative_energy_residual=np.max(abs(data["energy_error_J"])) / np.max(kin),
        relative_balance=np.max(data["equilibrium_error"]) / norm(force),
        checked_steps=sample,
        relative_panel_force_error=norm(projected - force[sample]) / norm(force[sample]),
        relative_panel_lift_error=np.max(abs(dp.sum(axis=1) * g.dx * g.dy - data["lift_N"][sample]))
        / np.max(abs(data["lift_N"][sample])),
        positive_peak_s=t[peaks],
        positive_peak_m=h[peaks],
    )


def predict(beam, controls, station, *, pilot=False, compact=False):
    """Structural and fluid calculations independent of all target measurements."""
    settings = controls["reference"]
    result = dict(
        mass_axis_over_c=(beam.axis + beam.offset) / beam.chord,
        radius_over_c=beam.radius / beam.chord,
        beam=asdict(beam),
        dry=dry(beam, station, settings["count"], modes=4 if compact else 3),
        small=direct_check(beam, controls),
    )
    if pilot:
        return result
    wing = beam.wing(**settings)
    roots = onset(wing, controls)
    p = roots[0]
    speeds = np.array(controls["speed_ratios"]) * p.speed_m_s
    contour = unstable_count(wing, speeds, samples=controls["contour_samples"])
    result.update(
        crossing=_crossing(wing, p),
        mode=neutral_mode(wing, p),
        roots_below_divergence=len(roots),
        contour=contour,
        variations=sensitivity(beam, settings, p, compact=compact),
    )
    if compact:
        # Dropping the second bending shape changes the participating modes,
        # so rescan instead of assuming the full-model branch survives.
        one = beam.wing(**{**settings, "count": 1})
        result["variations"]["modes1"] = dict(
            changes=dict(count=1), **_crossing(one, onset(one, controls)[0])
        )
    else:
        result["releases"] = [release(wing, p, controls, q) for q in controls["release_ratios"]]
    return result


def compare(result, measured, index, settings):
    """Measured values are diagnostics only. The modified tip was not modeled."""
    beam = Beam(**result["beam"])
    dry_test = np.asarray(measured["still_air_modified_tip_Hz"][index])
    test_speed = measured["zero_sweep_speed_ft_s"][index] * FT
    p = result.get("crossing", result["small"]["crossing"])
    return dict(
        measured_speed_m_s=test_speed,
        speed_delta_percent=100 * (p["speed_m_s"] / test_speed - 1),
        pole_at_test_speed=asdict(beam.wing(**settings).pole(test_speed, p["omega_rad_s"])),
        modified_tip_Hz=dry_test,
        dry_delta_percent=100 * (result["dry"]["frequency_Hz"] / dry_test - 1),
        uncoupled_apparent_radius_over_c=np.sqrt(beam.GJ / beam.line_mass)
        / (4 * beam.span * beam.chord * dry_test[1]),
    )


def loring_beam(data):
    """Treat Lillico App.3 radius as about the elastic axis and shift to the mass axis."""
    chord = data["chord_m"]
    e = data["mass_axis_over_c"] - data["axis_over_c"]
    k2 = data["axis_radius_over_c"] ** 2 - e**2
    if k2 <= 0 or data["axis_radius_over_c"] <= 0:
        raise ValueError("section radius must exceed the magnitude of the mass-axis offset")
    return Beam(
        span=data["span_m"],
        chord=chord,
        axis=data["axis_over_c"] * chord,
        offset=e * chord,
        radius=chord * np.sqrt(k2),
        line_mass=data["mass_kg_per_m"],
        EI=data["EI_Nm2"],
        GJ=data["GJ_Nm2"],
    )


def companion(spec, controls):
    data = spec["input"]
    settings = dict(controls["reference"], rho=data["air_kg_per_m3"], mirror=data["mirror"])
    beam = loring_beam(data)
    result = predict(beam, dict(controls, reference=settings), 1.0, compact=True)
    p, measured = result["crossing"], spec["measurements"]
    wing = beam.wing(**settings)
    result["comparison"] = dict(
        mass_axis_inertia_kg_m=beam.line_mass * beam.radius**2,
        dry_delta_percent=100 * (result["dry"]["frequency_Hz"] / measured["dry_Hz"] - 1),
        speed_delta_percent=100 * (p["speed_m_s"] / measured["speed_m_s"] - 1),
        frequency_delta_percent=100 * (p["frequency_Hz"] / measured["frequency_Hz"] - 1),
        pole_at_test_speed=asdict(wing.pole(measured["speed_m_s"], p["omega_rad_s"])),
        contour_at_test_speed=unstable_count(
            wing, [measured["speed_m_s"]], samples=controls["contour_samples"]
        )[0],
    )
    return result


def study(config, pilot=False):
    data, controls = config["input"], config["controls"]
    baseline, alternates = [], []

    def run(index, rad):
        beam = model(data, data["mass_axes_over_c"][index], rad)
        return index, predict(beam, controls, data["station_over_span"], pilot=pilot)

    for i, r in enumerate(data["radius_over_c"]):
        if pilot and i != 2:
            continue
        baseline.append(run(i, r))
        alt = data["alternate_radius_over_c"][i]
        if r != alt:
            alternates.append(run(i, alt))
    settings = controls["reference"]
    if pilot:
        settings = {**settings, **controls["direct"]}
    for i, result in baseline + alternates:
        result["comparison"] = compare(result, config["measurements"], i, settings)
    return dict(
        protocol=config,
        pilot=pilot,
        results=[x for _, x in baseline],
        alternates=[x for _, x in alternates],
        loring=None if pilot else companion(config["loring_companion"], controls),
    )


def plot(report, path):
    """Compare speeds, torsion, and release poles without attributing a pooled f to a case."""
    import matplotlib.pyplot as plt

    if report["pilot"]:
        raise ValueError("the summary plot requires a complete sweep")
    rows = report["results"]
    alternate = {r["mass_axis_over_c"]: r for r in report["alternates"]}
    g = [r["mass_axis_over_c"] for r in rows]
    variants = [alternate.get(x, r) for x, r in zip(g, rows)]
    navy, blue, orange, green = "#163447", "#106f9c", "#cc5c21", "#178065"
    styles = {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#c2ced5",
        "axes.labelcolor": navy,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "font.size": 9,
        "legend.frameon": False,
        "axes.titleweight": "bold",
    }
    with plt.rc_context(styles):
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.1))
        a, b, c = axes
        fig.subplots_adjust(top=0.69, bottom=0.21, left=0.065, right=0.955, wspace=0.45)
        fig.text(0.023, 0.935, "Fixed-root wing at zero sweep", weight="bold", fontsize=14)
        fig.text(
            0.023,
            0.875,
            "RAE open jet  /  ARC R&M 2796     •     1.219 m span     •     0.305 m chord     •     Zero incidence",
            color="#4e6675",
        )
        for ax in axes:
            ax.grid(axis="y", color="#dae4e9", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=2)
        for ax, key, label, field in [
            (a, "measured_speed_m_s", "Flutter speed  (m/s)", lambda r: r["crossing"]["speed_m_s"]),
            (b, "modified_tip_Hz", "First torsion  (Hz)", lambda r: r["dry"]["frequency_Hz"][1]),
        ]:
            points = [r["comparison"][key] for r in rows]
            if ax is b:
                points = [v[1] for v in points]
            ax.set_title(label, loc="left", fontsize=10, pad=10)
            ax.set_xlabel("Mass axis  $x_G/c$", labelpad=4)
            ax.set_xticks(g, [f"{x:.2f}" for x in g])
            ax.set_xlim(min(g) - 0.01, max(g) + 0.01)
            ax.plot(
                g,
                [field(r) for r in rows],
                marker="o",
                color=blue,
                linewidth=1.6,
                ms=5,
                label="Model with manual radius reading",
            )
            if alternate:
                ax.plot(
                    g,
                    [field(r) for r in variants],
                    marker="o",
                    fillstyle="none",
                    linestyle="--",
                    color=orange,
                    linewidth=1.4,
                    ms=5,
                    label="Model with OCR radius",
                )
            ax.plot(
                g,
                points,
                marker="x",
                color=navy,
                linewidth=0,
                ms=8,
                mew=2,
                label="Experiment (altered tip in resonance tests)",
            )
            ax.margins(y=0.12)
        fig.legend(
            *a.get_legend_handles_labels(),
            loc="upper left",
            bbox_to_anchor=(0.014, 0.86),
            ncol=3,
            fontsize=9,
            handlelength=2,
        )
        c.set_title("Tip peaks at $x_G/c=0.50$", loc="left", fontsize=10, pad=10)
        c.set_xlabel("Time after release  (s)", labelpad=4)
        c.set_ylabel("Downward displacement  (µm)")
        for release_data, color in zip(rows[-1]["releases"], [green, blue, orange]):
            t = np.asarray(release_data["positive_peak_s"])
            y = np.asarray(release_data["positive_peak_m"]) * 1e6
            j = np.argmin(abs(t - 1.0))
            c.semilogy(t, y, "o", ms=3.5, color=color)
            x = np.array([0.0, 2.5])
            c.plot(
                x,
                y[j] * np.exp(release_data["growth_per_s"] * (x - t[j])),
                color=color,
                linewidth=1.1,
            )
            c.annotate(
                f"{release_data['ratio']:.0%}",
                (t[-1], y[-1]),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=color,
                weight="bold",
                fontsize=8,
            )
        c.set_xlim(0, 2.9)
        c.set_xticks(np.arange(0, 3, 0.5))
        fig.text(
            0.023,
            0.026,
            "Right panel shows simulated tip peaks (dots) and growth rates from stability analysis (lines). Speeds are fractions of predicted onset.",
            fontsize=8,
            color="#4e6675",
        )
        fig.savefig(path, dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    parser.add_argument(
        "--pilot", action="store_true", help="coarse eigenspectrum for the aft setting"
    )
    args = parser.parse_args()
    if args.figure and args.pilot:
        parser.error("--figure requires the complete sweep")
    if args.figure and args.out.resolve() == args.figure.resolve():
        parser.error("output and figure must be distinct")
    for dest in (args.out, args.figure):
        if dest:
            if dest.exists():
                raise FileExistsError(dest)
            dest.parent.mkdir(exist_ok=True, parents=True)
    report = study(json.loads(args.case.read_text(encoding="utf-8")), args.pilot)
    report["input_sha256"] = sha256(args.case)
    report["source_sha256"] = {
        name: sha256(ROOT / name)
        for name in (
            "terra/cantilever_flutter.py",
            "terra/flutter.py",
            "terra/vortex.py",
            "terra/response.py",
            "tools/vortex_spectrum.py",
            "tools/molyneux_study.py",
        )
    }
    save_json(args.out, report)
    if args.figure:
        plot(report, args.figure)
    for row in report["results"] + report["alternates"]:
        p = row.get("crossing", row["small"]["crossing"])
        print(
            f"g={row['mass_axis_over_c']:.2f}  kG={row['radius_over_c']:.3f}  "
            f"{p['speed_m_s']:.3f} m/s  {p['frequency_Hz']:.3f} Hz  "
            f"speed difference {row['comparison']['speed_delta_percent']:+.2f}%"
        )
    if report["loring"]:
        p = report["loring"]["crossing"]
        print(f"Loring   {p['speed_m_s']:.3f} m/s  {p['frequency_Hz']:.3f} Hz")


if __name__ == "__main__":
    main()
