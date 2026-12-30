"""Time-series diagnostics. Separate a forced response from a free-decay fit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import linalg, optimize, signal

from .output import numeric_history


def _series(t, y):
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 8
        or y.shape != t.shape
        or not np.isfinite(t).all()
        or not np.isfinite(y).all()
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("expected at least eight finite samples in increasing time")
    return t, y


def harmonic(t, y, f):
    """Least-squares amplitude and phase relative to a sine at t=0, with drift."""
    t, y = _series(t, y)
    if not (1.0 <= f * (t[-1] - t[0]) and f * np.max(np.diff(t)) < 0.5):
        raise ValueError("analysis needs at least one resolved cycle")
    a = 2 * np.pi * f * t
    X = np.column_stack([np.ones_like(t), t - t.mean(), np.sin(a), np.cos(a)])
    z, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank != 4:
        raise ValueError("cannot separate drift from forcing")
    residual = y - X @ z
    return dict(
        offset=float(z[0]),
        drift_per_s=float(z[1]),
        amplitude=float(np.hypot(z[2], z[3])),
        phase_deg=float(np.degrees(np.arctan2(z[3], z[2]))),
        residual_rms=float(np.sqrt(np.mean(residual**2))),
    )


def dominant(t, y):
    """Strongest nonzero Hann-window FFT bin after removing a linear trend."""
    t, y = _series(t, y)
    dt = (t[-1] - t[0]) / (len(t) - 1)
    if not np.allclose(np.diff(t), dt, atol=1e-14, rtol=1e-8):
        raise ValueError("frequency analysis requires uniform sampling")
    a = signal.detrend(y)
    window = np.hanning(len(t))
    v = 2 * abs(np.fft.rfft(a * window)) / np.sum(window)
    j = 1 + np.argmax(v[1:])
    df = 1.0 / (len(t) * dt)
    return dict(
        bin_Hz=float(j * df),
        resolution_Hz=float(df),
        bin_amplitude=float(v[j]),
        peak_to_peak=float(np.ptp(y)),
        mean=float(np.mean(y)),
        std=float(np.std(y)),
    )


def envelope(t, y):
    """Fit a single exponentially modulated oscillation plus a drifting mean.

    Applicability must be assessed from residuals and sensitivity to window.
    A fitted growth rate alone does not separate ongoing excitation, transient
    flow development, mode beating or numerical dissipation from flutter.
    """
    t, y = _series(t, y)
    peak = dominant(t, y)
    duration = t[-1] - t[0]
    x = (t - t[0]) / duration
    y0 = signal.detrend(y)
    norm = np.linalg.norm(y0)
    f0 = duration * peak["bin_Hz"]
    if f0 < 2.5 or norm <= 1e-14 * max(1.0, np.linalg.norm(y)):
        return None

    def residual(z):
        g, f = z
        a = x * f * (2 * np.pi)
        env = np.exp(g * (x - 0.5))
        X = np.column_stack([np.ones_like(x), x, np.sin(a) * env, np.cos(a) * env])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        return (X @ b - y) / norm

    ftop = min(f0 + 1.5, (len(x) - 1) * 0.4999)
    if ftop <= f0:
        return None
    res = optimize.least_squares(residual, [0.0, f0], bounds=([-8, f0 - 1.5], [8, ftop]))
    g, f = res.x / duration
    return dict(
        frequency_Hz=float(f),
        growth_per_s=float(g),
        damping_ratio=float(-g / np.hypot(g, 2 * np.pi * f)),
        cycles=float(f * duration),
        relative_fit_error=float(np.linalg.norm(res.fun)),
        at_bound=bool(np.any(res.active_mask)),
    )


def pencil(t, channels, orders=(4, 6, 8)):
    """Joint matrix-pencil estimate of oscillatory poles, checked at several ranks.

    Scale channels independently, form two one-sample-shifted block Hankel
    matrices, then fit the retained exponentials to the *original* samples.
    Rank includes mean/drift poles. Do not identify weak or changing poles
    as flutter. See the response analysis notes in docs/wing.md.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or len(t) < 48:
        return None
    dt = (t[-1] - t[0]) / (len(t) - 1)
    if not np.allclose(np.diff(t), dt, atol=1.0e-14, rtol=1.0e-8):
        raise ValueError("matrix pencil requires uniform times")
    use = {}
    for name, y in channels.items():
        _, x = _series(t, y)
        scale = np.linalg.norm(signal.detrend(x))
        if scale > 1.0e-13 * max(1.0, np.linalg.norm(x)):
            use[name] = (x - x.mean()) / scale
    if not use:
        return None
    y = np.column_stack(list(use.values()))
    # Uniform, nonoverlapping block averages preserve an exponential's
    # discrete pole at the new sampling interval. Avoid fitting near Nyquist.
    stride = max(1, int(np.ceil(len(t) / 512)))
    n = len(y) // stride
    coarse = y[: n * stride].reshape(n, stride, -1).mean(axis=1)
    delay = min(n // 3, 80)
    blocks = np.vstack([np.lib.stride_tricks.sliding_window_view(x, delay).T for x in coarse.T])
    x0, x1 = blocks[:, :-1], blocks[:, 1:]
    left, sigma, right = linalg.svd(x0, full_matrices=False)
    if sigma[0] <= 0:
        return None
    limit = int(np.count_nonzero(sigma > sigma[0] * 1.0e-11))
    xp = t - t.mean()
    duration = t[-1] - t[0]
    fits = []
    for r in sorted(set(min(k, limit) for k in orders)):
        if r < 2:
            continue
        reduced = ((left[:, :r].T @ x1) @ right[:r].T) / sigma[:r]
        roots = linalg.eigvals(reduced)
        roots = roots[(roots.imag > 1.0e-7) & (abs(roots) > 1.0e-12)]
        poles = np.log(roots) / (dt * stride)
        matrix = [np.ones_like(xp), xp / duration]
        modes = []
        for p in sorted(poles, key=lambda p: p.imag):
            f = float(p.imag / (2 * np.pi))
            if f * duration < 1.5 or f * dt * stride > 0.25 or abs(p.real * duration) > 40.0:
                continue
            v = np.exp(p * xp)
            matrix.extend([v.real, v.imag])
            modes.append(
                dict(
                    frequency_Hz=f,
                    growth_per_s=float(p.real),
                    cycles=f * duration,
                    damping_ratio=float(-p.real / abs(p)),
                )
            )
        X = np.column_stack(matrix)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        for j, mode in enumerate(modes):
            ids = slice(2 + 2 * j, 4 + 2 * j)
            mode["relative_norm"] = dict(zip(use, np.linalg.norm(X[:, ids] @ b[ids], axis=0)))
        fits.append(
            dict(
                rank=r,
                relative_fit_error=dict(zip(use, np.linalg.norm(X @ b - y, axis=0))),
                oscillatory=modes,
            )
        )
    return dict(block_length=stride, pole_sample_Hz=1.0 / (dt * stride), fits=fits)


def analyze(folder, after=None):
    path = Path(folder)
    cfg = json.loads((path / "case.json").read_text())
    if (
        cfg.get("kind") not in ("wing", "beam-wing")
        or json.loads((path / "status.json").read_text())["status"] != "complete"
    ):
        raise ValueError("expected a completed wing run")
    data = numeric_history(path / "history.csv")
    if data.ndim != 1 or len(data) < 8 or not np.all(np.diff(data["step"]) == 1):
        raise ValueError("expected sequential accepted samples")
    time = data["time_s"]
    dt = time[1] - time[0]
    start = 0.5 * (time[-1] + time[0]) if after is None else float(after)
    ii = time >= start
    t = time[ii]
    if len(t) < 8:
        raise ValueError("analysis window needs at least eight accepted samples")
    channels = ("tip_z_m", "twist_deg", "CL", "CD", "upstream_z_m_s", "wake_z_m_s")
    channels += tuple(
        k for k in ("upper_p_Pa", "inlet_p_Pa", "downstream_p_Pa") if k in data.dtype.names
    )
    if "CL_exterior_estimate" in data.dtype.names:
        channels += ("CL_exterior_estimate", "CD_exterior_estimate", "CM_exterior_estimate")
    if "pitch_deg" in data.dtype.names:
        channels += ("pitch_deg", "plunge_m", "elastic_twist_deg", "generalized_pitch_Nm")
    if cfg["kind"] == "beam-wing":
        channels += ("tip_axis_z_m", "clamp_flexure_Nm", "clamp_torsion_Nm")
    spectrum = {name: dominant(t, data[name][ii]) for name in channels}
    out = dict(
        window_s=[float(t[0]), float(t[-1])],
        samples=len(t),
        frequency_bins=spectrum,
        peak_coupling_ratio=float(np.max(data["ratio"])),
        mean_iterations=float(np.mean(data["iterations"])),
        energy_peak_J=float(np.max(data["kinetic_J"] + data["elastic_J"])),
        energy_balance_J=float(np.max(abs(data["energy_error_J"]))),
        fluid_work_J=float(np.sum(data["work_J"][ii])),
        structural_dissipation_J=float(np.sum(data["damping_J"][ii])),
    )
    load_work = data["work_J"][ii]
    outer = data["outer_work_J"][ii] if "outer_work_J" in data.dtype.names else load_work
    if "joint_defect_J" in data.dtype.names:
        parts = {
            p["name"]: data[p["name"] + "_work_J"][ii]
            for p in cfg["pockets"]
            if p.get("filled", True)
        }
        if "outer_work_J" not in data.dtype.names or not np.allclose(
            load_work, outer + sum(parts.values()), rtol=1e-10, atol=1e-18
        ):
            raise ValueError("exterior and chamber work do not sum to total work")
        out["work_by_region_J"] = {"outer": float(outer.sum())}
        out["work_by_region_J"].update({k: float(v.sum()) for k, v in parts.items()})
        out["max_joint_defect_J"] = float(np.max(abs(data["joint_defect_J"][ii])))
    pulse = cfg.get("root_pulse")
    if pulse is not None:
        act = data["pulse_work_J"][ii]
        if "outer_work_J" not in data.dtype.names or not np.allclose(
            load_work, outer + act, rtol=1e-10, atol=1e-18
        ):
            raise ValueError("actuator and fluid work do not sum to total work")
        out.update(
            total_work_J=float(load_work.sum()),
            pulse_work_J=float(act.sum()),
            fluid_work_J=float(outer.sum()),
            pulse_end_s=pulse["start_s"] + pulse["duration_s"],
        )
    if "slip_rms_m_s" in data.dtype.names:
        out["peak_slip_rms_fraction"] = float(np.max(data["slip_rms_m_s"]) / cfg["speed_m_s"])
        out["mean_window_slip_fraction"] = float(
            np.mean(data["slip_rms_m_s"][ii]) / cfg["speed_m_s"]
        )
    if "links" in data.dtype.names:
        out["links"] = dict(
            window_fallback_fraction=float(
                data["fallback_links"][ii].sum() / max(1, data["links"][ii].sum())
            ),
            covered_sites=int(data["covered_sites"][ii].sum()),
            uncovered_sites=int(data["uncovered_sites"][ii].sum()),
            sum_abs_wall_mass_error_kg=float(np.abs(data["wall_mass_error_kg"][ii]).sum()),
            sum_wall_mass_correction_kg=float(data["wall_mass_correction_kg"][ii].sum()),
            wall_transport_impulse_Ns=[
                float(data["wall_transport_" + k + "_Ns"][ii].sum()) for k in "xyz"
            ],
        )
    # The wall velocity used for the streamed impulse may be a midpoint
    # or endpoint velocity. The power correction uses that same convention.
    endpoint = data["ib_body_J"][ii]
    velocity_gap = dt * data["coupling_power_gap_W"][ii]
    temporal = outer - endpoint - velocity_gap
    out["interface_work"] = dict(
        endpoint_body_J=float(endpoint.sum()),
        corrected_velocity_J=float(velocity_gap.sum()),
        sum_abs_velocity_correction_J=float(abs(velocity_gap).sum()),
        time_quadrature_difference_J=float(temporal.sum()),
        sum_abs_time_quadrature_difference_J=float(abs(temporal).sum()),
        sum_abs_newmark_work_J=float(abs(outer).sum()),
    )
    if cfg.get("outer_time_scheme") == "impulse":
        report = out["interface_work"]
        report["interval_body_J"] = report.pop("endpoint_body_J")
    if "ib_fluid_J" in data.dtype.names:
        projection = endpoint + data["ib_fluid_J"][ii]
        out["interface_work"].update(
            projection_change_J=float(projection.sum()),
            max_projection_gain_J=float(max(0.0, projection.max())),
        )
    f = float(cfg.get("gust_frequency_Hz", 0))
    if "pitch_deg" in channels:
        out["work_by_coordinate_J"] = {
            k: float(data[k + "_work_J"][ii].sum()) for k in ("plunge", "pitch", "elastic")
        }
        if "work_quadrature_gap_J" in data.dtype.names:
            out["work_quadrature_gap_J"] = float(data["work_quadrature_gap_J"][ii].sum())
    if cfg["kind"] == "beam-wing":
        out["work_by_coordinate_J"] = {
            k: float(data[k + "_work_J"][ii].sum()) for k in ("bending", "torsion")
        }
        out["beam_motion"] = cfg.get("beam_motion", "linear")
        out["peak_work_projection_error_J"] = float(abs(data["work_projection_error_J"][ii]).max())
        if out["beam_motion"] == "rotating":
            out["work_quadrature_gap_J"] = float(data["work_projection_error_J"][ii].sum())
            out["peak_generalized_power_gap_W"] = float(
                abs(data["generalized_power_gap_W"][ii]).max()
            )
    gust = cfg.get("gust_amplitude_m_s", 0) > 0
    cutoff = cfg.get("gust_cycles", 0) / f if gust and cfg.get("gust_cycles", 0) else np.inf
    if pulse is not None and (
        t[0] - dt < out["pulse_end_s"] - dt * 1e-10 or np.any(data["pulse_work_J"][ii])
    ):
        out["regime"] = "mechanical pulse or pre-release window"
    elif gust and t[-1] <= cutoff and (t[-1] - t[0]) * f >= 1:
        out["regime"] = "forced"
        out["forcing_Hz"] = f
        out["cycles"] = (t[-1] - t[0] + dt) * f
        out["harmonic"] = {name: harmonic(t, data[name][ii], f) for name in channels}
        upstream = out["harmonic"]["upstream_z_m_s"]
        if upstream["amplitude"] > 1.0e-12 * cfg["speed_m_s"]:
            out["relative_to_upstream_deg"] = {
                k: float((row["phase_deg"] - upstream["phase_deg"] + 180.0) % 360.0 - 180.0)
                for k, row in out["harmonic"].items()
                if row["amplitude"] > 0
            }
        out["ramp_in_window"] = bool(t[0] < cfg["ramp_steps"] * dt)
        if (t[-1] - t[0]) * f >= 2.1:
            halves = np.array_split(np.where(ii)[0], 2)
            out["tip_half_windows"] = [harmonic(time[k], data["tip_z_m"][k], f) for k in halves]
    elif t[0] >= cutoff or not gust:
        out["regime"] = "gust off at inlet"
        out["single_mode_fit"] = envelope(t, data["tip_z_m"][ii])
        if "pitch_deg" in channels or cfg["kind"] == "beam-wing":
            if cfg["kind"] == "beam-wing":
                names = ("twist_deg", "tip_axis_z_m", "clamp_flexure_Nm", "clamp_torsion_Nm")
                out["twist_fit"] = envelope(t, data["twist_deg"][ii])
            else:
                names = ("pitch_deg", "plunge_m", "tip_z_m")
                out["pitch_fit"] = envelope(t, data["pitch_deg"][ii])
            motion = {k: data[k][ii] for k in names}
            out["matrix_pencil"] = pencil(t, motion)
            j = len(t) // 4
            out["late_pencil"] = pencil(t[j:], {k: v[j:] for k, v in motion.items()})
        out["late_fit"] = (
            envelope(t[len(t) // 4 :], data["tip_z_m"][ii][len(t) // 4 :]) if len(t) > 12 else None
        )
    else:
        out["regime"] = "mixed or short window"
    return out
