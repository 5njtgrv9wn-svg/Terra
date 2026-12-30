"""Post-pulse oscillatory growth comparison at fixed discretization."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from .output import numeric_history
from .response import analyze, dominant, envelope
from .wing import WingCase


def cycles(t, y):
    """Rate from full crest/trough pairs, independent of the exponential fit."""
    t, y = np.asarray(t), np.asarray(y)
    spectrum = dominant(t, y)
    if spectrum["bin_Hz"] * (t[-1] - t[0]) < 2.5 or spectrum["peak_to_peak"] < 1e-12:
        return None
    period = 1.0 / spectrum["bin_Hz"]
    samples = period / (t[1] - t[0])
    if samples < 8:
        return None
    width = max(3, 2 * round(samples / 16) + 1)
    z = savgol_filter(y, width, 2)
    peaks = find_peaks(z, distance=0.65 * samples)[0]
    troughs = find_peaks(-z, distance=0.65 * samples)[0]
    tc, amplitude = [], []
    for p in peaks:
        j = int(np.searchsorted(troughs, p))
        if j == 0 or j == len(troughs):
            continue
        a, b = troughs[j - 1], troughs[j]
        h = 0.5 * (z[p] - np.interp(t[p], t[[a, b]], z[[a, b]]))
        if h <= 0:
            continue
        tc.append(t[p])
        amplitude.append(h)
    if len(tc) < 3:
        return None
    log_a = np.log(amplitude)
    g, offset = np.polyfit(tc, log_a, 1)
    return dict(
        pairs=len(tc),
        frequency_Hz=float(1.0 / np.mean(np.diff(tc))),
        growth_per_s=float(g),
        log_error=float(np.sqrt(np.mean((log_a - np.polyval([g, offset], tc)) ** 2))),
        amplitude_deg=amplitude,
        crest_s=tc,
    )


def _poles(pencil, channel="pitch_deg"):
    """Dominant component in one observable of a joint motion fit."""
    poles = []
    for fit in (pencil or {}).get("fits", []):
        err = fit["relative_fit_error"].get(channel)
        if not fit["oscillatory"] or err is None:
            continue
        p = max(fit["oscillatory"], key=lambda x: x["relative_norm"].get(channel, 0))
        poles.append(
            dict(
                rank=fit["rank"],
                relative_fit_error=float(err),
                relative_norm=float(p["relative_norm"].get(channel, 0)),
                channel_norms=p["relative_norm"],
                frequency_Hz=p["frequency_Hz"],
                growth_per_s=p["growth_per_s"],
            )
        )
    return poles


def _window(t, y, pencil):
    return dict(
        first_s=float(t[0]),
        last_s=float(t[-1]),
        pitch=envelope(t, y),
        crests=cycles(t, y),
        joint=_poles(pencil),
        plunge_joint=_poles(pencil, "plunge_m"),
        tip_joint=_poles(pencil, "tip_z_m"),
    )


def evaluate(windows):
    """Conservative direction screen on two windows. Retain failed estimates."""
    reasons, rates, frequencies = [], [], []
    for name, window in windows.items():
        pitch, crests = window["pitch"], window["crests"]
        if (
            not pitch
            or pitch["at_bound"]
            or pitch["cycles"] < 4
            or pitch["relative_fit_error"] > 0.15
        ):
            reasons.append(name + " single pitch fit")
        if not crests or crests["pairs"] < 4 or crests["log_error"] > 0.15:
            reasons.append(name + " crest pairs")
        qualified = [
            pole
            for pole in window["joint"]
            if pole["relative_norm"] >= 0.5 and pole["relative_fit_error"] <= 0.15
        ]
        if not qualified:
            reasons.append(name + " joint pitch pole")
        for record in [pitch, crests, *qualified]:
            if record is None:
                continue
            rates.append(float(record["growth_per_s"]))
            frequencies.append(float(record["frequency_Hz"]))
    if frequencies and max(abs(f / frequencies[0] - 1) for f in frequencies) > 0.10:
        reasons.append("inconsistent frequencies")
    if not rates or min(rates) <= 0 <= max(rates):
        reasons.append("rate sign")
    return dict(
        direction="uncertain" if reasons else ("growth" if min(rates) > 0 else "decay"),
        issues=reasons,
        range_per_s=[min(rates), max(rates)] if rates else None,
    )


def _signature(path):
    cfg = json.loads((path / "case.json").read_text())
    if cfg.pop("kind") != "wing" or not cfg.get("mount"):
        raise ValueError("sweep needs spring-mounted wing runs")
    c = WingCase(**cfg)
    if (
        c.gust_amplitude_m_s
        and not c.gust_cycles
        or (not c.gust_amplitude_m_s and not c.root_pulse)
    ):
        raise ValueError("specify a finite pulse to compare post-pulse runs")
    key = asdict(c)
    del key["wake_interval"]
    for k in (
        "section_thickness_scale",  # absent on spring mounts
        "steps",
        "speed_m_s",
        "ramp_steps",
        "checkpoint_every",
        "snapshots",
        "threads",
        "save_volume",
    ):
        del key[k]
    meta = json.loads((path / "metadata.json").read_text())
    if meta.get("restart_step", 0) != 0:
        raise ValueError("use complete time histories from rest")
    if "design_sha256" in meta:
        digest = meta["design_sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or not all(d in "0123456789abcdef" for d in digest)
        ):
            raise ValueError("invalid physical wing design digest")
        key["design_sha256"] = digest
    key["astra_sha256"] = meta["astra_sha256"]
    key["material_record"] = meta["material"]
    return c, key


def sample(path, c, after):
    """Keep the pitch, joint mode, crest, work and coupling diagnostics."""
    path = Path(path)
    analysis = analyze(path, after=after)
    if analysis["regime"] != "gust off at inlet":
        raise ValueError("sweep analysis window overlaps inlet excitation")
    d = numeric_history(path / "history.csv")
    t = d["time_s"]
    if len(d) != c.steps or not np.allclose(
        t, c.dt * np.arange(1, c.steps + 1), rtol=1e-10, atol=1e-13
    ):
        raise ValueError("expected a complete uniformly sampled record")
    first = int(np.searchsorted(t, after))
    if first < 1 or len(t) - first < 64 or np.max(abs(d["gust_m_s"][first:])) > 1e-10:
        raise ValueError("expected at least 64 post-pulse steps and no commanded gust")
    start2 = first + (len(d) - first) // 4
    y = d["pitch_deg"]
    windows = dict(
        full=_window(t[first:], y[first:], analysis["matrix_pencil"]),
        late=_window(t[start2:], y[start2:], analysis["late_pencil"]),
    )
    total = d["kinetic_J"] + d["elastic_J"]
    return dict(
        run=path.name,
        speed_m_s=c.speed_m_s,
        dt_s=c.dt,
        windows=windows,
        **evaluate(windows),
        peak_coupling_ratio=analysis["peak_coupling_ratio"],
        upstream_rms_m_s=float(np.sqrt(np.mean(d["upstream_z_m_s"][first:] ** 2))),
        work_by_coordinate_J=analysis["work_by_coordinate_J"],
        work_J=analysis["fluid_work_J"],
        dissipation_J=analysis["structural_dissipation_J"],
        change_J=float(total[-1] - total[first - 1]),
        peak_balance_error_J=analysis["energy_balance_J"],
        peak_energy_J=analysis["energy_peak_J"],
        support_motion=c.support_motion,
        # Length added to a rigid support arm solely by linearized rotation.
        # Keep this separate from the fit and sign screens.
        peak_rigid_arm_stretch=float(np.hypot(1, np.deg2rad(y)).max() - 1)
        if c.support_motion == "linear"
        else 0.0,
        work_quadrature_gap_J=analysis.get("work_quadrature_gap_J", 0.0),
        peak_abs_pitch_deg=float(np.max(abs(y))),
        peak_abs_tip_m=float(np.max(abs(d["tip_z_m"]))),
    )


def brackets(rows):
    """Adjacent, same-branch sign changes only. Never skip an unqualified speed."""
    changes = []
    for a, b in zip(rows, rows[1:]):
        if {a["direction"], b["direction"]} != {"growth", "decay"}:
            continue
        fa, fb = [u["windows"]["full"]["pitch"] for u in (a, b)]
        if abs(fb["frequency_Hz"] / fa["frequency_Hz"] - 1) > 0.1:
            continue
        u, v = a["speed_m_s"], b["speed_m_s"]
        ga, gb = fa["growth_per_s"], fb["growth_per_s"]
        changes.append(
            dict(
                limits_m_s=[u, v],
                change=a["direction"] + " to " + b["direction"],
                secant_m_s=u - ga * (v - u) / (gb - ga),
            )
        )
    return changes


def sweep(paths, *, after=None, starts=None):
    """Read compatible completed runs. Compare signs without pooling different grids."""
    paths = [Path(path) for path in paths]
    if paths and json.loads((paths[0] / "case.json").read_text()).get("kind") == "beam-wing":
        from .beam_sweep import beam_sweep

        return beam_sweep(paths, after=after, starts=starts)
    if starts is not None:
        raise ValueError("three starts are available for beam-wing only")
    if after is None:
        after = 0.3
    if not np.isfinite(after) or len(paths) < 2:
        raise ValueError("choose a finite start time and at least two speeds")
    cases = [_signature(path) for path in paths]
    base, key = cases[0]
    if len({c.speed_m_s for c, k in cases}) != len(paths):
        raise ValueError("provide one run per speed")
    for c, k in cases:
        if k != key or any(
            abs(x * c.dt - y * base.dt) > max(c.dt, base.dt)
            for x, y in [(c.steps, base.steps), (c.ramp_steps, base.ramp_steps)]
        ):
            raise ValueError("mismatched model, grid, flow library, duration or ramp")
        end = c.gust_cycles / c.gust_frequency_Hz if c.gust_amplitude_m_s else 0.0
        if c.root_pulse is not None:
            end = max(end, c.root_pulse["start_s"] + c.root_pulse["duration_s"])
        if after < end + 2 * c.chord_m / c.speed_m_s:
            raise ValueError("allow two transit times after the pulse")
    rows = [sample(path, c, after) for path, (c, _) in zip(paths, cases)]
    rows.sort(key=lambda row: row["speed_m_s"])
    return dict(
        after_s=after,
        duration_s=base.dt * base.steps,
        ramp_s=base.dt * base.ramp_steps,
        inputs=key,
        rows=rows,
        brackets=brackets(rows),
        interpretation="Numerical pitch growth on a single discretization. Secants are for further checks only.",
    )
