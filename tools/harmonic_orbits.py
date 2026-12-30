"""Offline projection of section gains onto six archived free-wing orbits.

This is separate from the prescribed-motion study. No flow or structural
time stepping occurs here. Every method sees the same frozen trajectory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.grid_phase import CHORD, END, PIVOT, SPAN, START, close, history, read_json
from tools.harmonic_section import METHODS, B
from tools.harmonic_transfer import complex_data, work

CONTROLS = {(24, 6): "base6", (24, 9): "base9", (32, 9): "fine9"}
SIGNALS = ("h/b", "pitch_rad", "CL", "generalized_CM_ea")


def fit(t, signals, frequency, nuisance):
    """Fit the four real signals jointly, returning sine + i cosine coefficients."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(signals, dtype=float)
    frequencies = (frequency,) if nuisance is None else (frequency, nuisance)
    if (
        t.ndim != 1
        or len(t) < 8
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(t).all()
        or y.shape != (len(t), 4)
        or not np.isfinite(y).all()
        or not np.isfinite(frequencies).all()
        or min(frequencies) <= 0
    ):
        raise ValueError("invalid sample window, signals or frequencies")
    basis = [np.ones_like(t), 2 * (t - t.mean()) / np.ptp(t)]
    for f in frequencies:
        phase = 2 * np.pi * f * t
        basis += [np.sin(phase), np.cos(phase)]
    design = np.column_stack(basis)
    coefs, _, rank, s = np.linalg.lstsq(design, y, rcond=None)
    if rank != len(basis):
        raise ValueError("degenerate harmonic fit")
    oscillation = np.linalg.norm(y - y.mean(axis=0), axis=0)
    residual = np.linalg.norm(y - design @ coefs, axis=0)
    gains = coefs[2] + 1j * coefs[3]
    if np.any(oscillation == 0) or abs(gains[1]) <= 1e-14:
        raise ValueError("missing pitch harmonic or constant signal")
    return gains, dict(
        frequency_Hz=frequency,
        nuisance_Hz=nuisance,
        condition=s[0] / s[-1],
        residual_rms=residual / np.sqrt(len(t)),
        residual_fraction=residual / oscillation,
        coefficients=coefs,
        amplitude=np.abs(gains),
    )


def matrix(data):
    coeff = data["coefficients"]
    return np.asarray(coeff["real"]) + 1j * np.asarray(coeff["imag"])


def decompose(t, r):
    """Exact real/imaginary split of work at unit pitch amplitude."""
    return dict(
        heave=-0.5 * t[0, 0].imag * abs(r) ** 2,
        pitch=t[1, 1].imag,
        cross_quadrature=r.real * (-0.5 * t[0, 1].imag + t[1, 0].imag),
        cross_in_phase=r.imag * (0.5 * t[0, 1].real + t[1, 0].real),
    )


def projection(gains, controls):
    """Preserve both the relative phase and the relative magnitude of heave."""
    orbit = gains[:2] / gains[1]
    static, total, previous, terms = {}, {}, {}, {}
    for method in METHODS:
        c = controls[method]
        static[method] = c["translation_only"]["harmonic_gain"][1] * orbit[0].imag
        t = matrix(c["measured"])
        total[method] = work(t @ orbit, orbit)
        previous[method] = work(matrix(c["previous"]) @ orbit, orbit)
        terms[method] = decompose(t, orbit[0])
        close(sum(terms[method].values()), total[method], "complex work decomposition")
    return dict(
        heave_per_pitch=complex_data(orbit[0]),
        pitch_amplitude_deg=np.rad2deg(abs(gains[1])),
        measured_wing_support_work=work(gains[2:] / gains[1], orbit),
        projected_work=total,
        work_terms=terms,
        previous_work=previous,
        static_translation_work=static,
        theory=work(matrix(controls["sharp"]["theory"]) @ orbit, orbit),
        roma_minus_sharp=dict(
            full=total["roma"] - total["sharp"],
            previous=previous["roma"] - previous["sharp"],
            static=static["roma"] - static["sharp"],
        ),
    )


def one(root, group, controls):
    """Require the same 3-D post-gust prefix and moment convention as the grid audit."""
    n, speed = group["n"], group["speed"]
    moving = group["moving"]
    path = root / moving["name"]
    cfg = read_json(path / "case.json")
    for key, value in (
        ("chord_m", CHORD),
        ("span_m", SPAN),
        ("rho_kg_m3", 1.2),
        ("lattice_speed", 0.06),
        ("cells_per_chord", n),
        ("speed_m_s", speed),
    ):
        close(cfg[key], value, key)
    close(cfg["mount"]["x_ea"], PIVOT, "pivot")
    plunge = cfg["mount"]["plunge_Hz"]
    close(plunge, 6.4, "plunge spring")
    if cfg.get("support_motion", "linear") != "linear":
        raise ValueError("expected linear mount")
    dt = CHORD * cfg["lattice_speed"] / (n * speed)
    count, start = round(END / dt), round(START / dt)
    close(count, moving["steps_in_prefix"], "prefix length")
    x, digest = history(path, count, dt, prefix=True)
    if digest != moving["history_prefix_sha256"]:
        raise ValueError(f"changed moving history in {path.name}")
    y = {k: v[start:] for k, v in x.items()}
    close(y["gust_m_s"], 0, "gust")
    close(y["inlet_m_s"], speed, "speed")
    qS = 0.5 * cfg["rho_kg_m3"] * speed**2 * CHORD * SPAN
    close(y["generalized_plunge_J"] / (qS * B), -y["CL"], "generalized plunge")
    moment = y["generalized_pitch_Nm"] / (qS * CHORD)
    close(np.mean(moment**2) ** 0.5, moving["CM_ea_rms"], "generalized pitch")
    signals = np.column_stack([y["plunge_m"] / B, np.deg2rad(y["pitch_deg"]), y["CL"], moment])
    frequency = controls["sharp"]["frequency_Hz"]
    for c in controls.values():
        close(
            [c["frequency_Hz"], c["n"], c["speed"], c["offset_dx"]],
            [frequency, n, speed, 0],
            "matched section control",
        )
    record = dict(
        source=path.name,
        n=n,
        speed=speed,
        wall=group["wall"],
        history_prefix_sha256=digest,
        samples=len(signals),
        measured_energy_rate_per_s=moving["measured_energy_rate_per_s"],
    )
    for name, nuisance in (("fit", plunge), ("without_nuisance", None)):
        gains, diagnostics = fit(y["time_s"], signals, frequency, nuisance)
        record[name] = {**diagnostics, **projection(gains, controls)}
    return record


def reuse(archive, group, controls):
    """Recompute projected work from the archived 3-D fit, without its raw history."""
    origin = group["moving"]
    candidates = [r for r in archive["records"] if r["source"] == origin["name"]]
    if (
        len(candidates) != 1
        or candidates[0]["history_prefix_sha256"] != origin["history_prefix_sha256"]
    ):
        raise ValueError("missing or mismatched archived orbit")
    result = candidates[0].copy()
    for field in ("fit", "without_nuisance"):
        original = result[field]
        close(original["frequency_Hz"], controls["sharp"]["frequency_Hz"], "archived frequency")
        a = np.asarray(original["coefficients"])
        gains = a[2] + 1j * a[3]
        close(abs(gains), original["amplitude"], "archived phasors")
        result[field] = {**original, **projection(gains, controls)}
    return result


def audit(root, grid_path, transfer_path, stored=None):
    grid, transfer = read_json(grid_path), read_json(transfer_path)
    archive = read_json(stored) if stored else None
    if transfer["grid_phase_sha256"] != sha256(grid_path):
        raise ValueError("grid study changed since prescribed-motion audit")
    if archive is not None and archive["grid_phase_sha256"] != sha256(grid_path):
        raise ValueError("grid study differs from the archived fits")
    close(grid["moving_window_s"], [START, END], "post-gust window")
    records = []
    for (n, speed), tag in CONTROLS.items():
        matching = [g for g in grid["groups"] if (g["n"], g["speed"]) == (n, speed)]
        selected = [c for c in transfer["groups"] if c["tag"] == tag]
        if sorted(g["wall"] for g in matching) != ["diffuse", "sharp"] or sorted(
            c["method"] for c in selected
        ) != sorted(METHODS):
            raise ValueError(f"missing or duplicate matched control for {tag}")
        controls = {c["method"]: c for c in selected}
        if archive is None:
            records.extend(one(root, g, controls) for g in matching)
        else:
            records.extend(reuse(archive, g, controls) for g in matching)
    return dict(
        records=records,
        grid_phase_sha256=sha256(grid_path),
        transfer_sha256=sha256(transfer_path),
        interval_s=[START, END],
        interval="open left, closed right",
        signals=SIGNALS,
        fit_rows=["constant", "centered linear", "sin f", "cos f", "sin nuisance", "cos nuisance"],
        work_unit="pi * q * S * c * abs(pitch phasor in radians)^2",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    studies = Path(__file__).resolve().parents[1] / "docs/studies"
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", type=Path)
    mode.add_argument("--use-fits", type=Path, help="reuse archived 3-D fits with new 2-D data")
    parser.add_argument("--grid", type=Path, default=studies / "grid-phase.json")
    parser.add_argument("--transfer", type=Path, default=studies / "harmonic-section.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save_json(args.out, audit(args.runs, args.grid, args.transfer, args.use_fits))


if __name__ == "__main__":
    main()
