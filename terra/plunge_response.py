"""Stationary-water ring-down and steady plunge diagnostics on accepted samples."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

# Cleaver et al. (2016), Table 2 and §3.2. The point at .300 is a plot reading.
IMPULSE_SR = 1.54
DRIVE = {0.3: (1.02, 3.4, "approximate Fig. 8a reading"), 1.5: (1.53, 98.0, "section 3.2")}


def _samples(t, y, n):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if (
        t.ndim != 1
        or y.shape[0] != len(t)
        or len(t) < n
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(t).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("need finite increasing sample times and matching signals")
    return t, y


def decay(time, value, maximum):
    """Fit offset, drift and one damped sinusoid to the unfiltered signal.

    Start at the strongest windowed spectral line between two resolved cycles
    and the prescribed dry first frequency. Keep the residual and frequency
    resolution visible. Other modes and noise can bias a single-pole fit.
    """
    t, y = _samples(time, value, 64)
    if y.ndim != 1 or not np.allclose(np.diff(t), t[1] - t[0], rtol=1e-7, atol=1e-12):
        raise ValueError("ring-down fit requires a uniform scalar history")
    x = t - t[0]
    trend = np.column_stack((np.ones_like(x), x / x[-1] - 0.5))
    detrend = y - trend @ np.linalg.lstsq(trend, y, rcond=None)[0]
    norm = np.linalg.norm(detrend)
    if norm <= np.finfo(float).eps * np.linalg.norm(y):
        return None
    n = 8 * len(t)
    freq = np.fft.rfftfreq(n, t[1] - t[0])
    power = np.abs(np.fft.rfft(np.hanning(len(t)) * detrend, n=n))
    low = 2 / x[-1]
    ok = (freq >= low) & (freq <= maximum)
    if not ok.any():
        return None
    peak = freq[ok][np.argmax(power[ok])]

    def fit(parameters):
        f, s = parameters
        a = 2 * np.pi * f * x
        envelope = np.exp(-s * x)
        H = np.column_stack((trend, envelope * np.cos(a), envelope * np.sin(a)))
        coeff = np.linalg.lstsq(H, y, rcond=None)[0]
        return (y - H @ coeff) / norm, coeff

    result = least_squares(
        lambda p: fit(p)[0],
        [peak, 0.1 / x[-1]],
        bounds=([low, 0.0], [maximum, 2 * np.pi * maximum]),
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    f, s = result.x
    residual, coeff = fit(result.x)
    return dict(
        damped_Hz=f,
        decay_per_s=s,
        inferred_damping_ratio=s / np.hypot(s, 2 * np.pi * f),
        undamped_Hz=np.hypot(f, s / (2 * np.pi)),
        start_amplitude=np.linalg.norm(coeff[2:]),
        relative_residual=np.linalg.norm(residual),
        fitted_cycles=f * x[-1],
        windowed_peak_Hz=peak,
        bin_Hz=1 / x[-1],
        fit_converged=bool(result.success),
        frequency_at_bound=bool(result.active_mask[0]),
    )


def _impulse(c, data, dry):
    t = data["time_s"]
    start = c.motion.rise_s + 0.5 * c.transit_s
    if t[-1] - start < 3.0 * c.transit_s or c.rigid:
        return None
    answers = {}
    for label, lo, hi in (
        ("all", start, t[-1]),
        ("early", start, (start + t[-1]) / 2),
        ("late", (start + t[-1]) / 2, t[-1]),
    ):
        keep = (t >= lo) & (t <= hi)
        row = {"first_s": t[keep][0], "last_s": t[keep][-1], "samples": int(keep.sum())}
        # Force applied to the transducer includes plate inertia. Fluid force
        # alone is recorded separately throughout.
        for signal, values in [
            ("balance", -data["root_force_N"]),
            ("water", data["lift_N"]),
            ("tip", data["relative_tip_m"]),
        ]:
            estimate = decay(t[keep], values[keep], dry)
            if estimate is not None:
                sr = estimate["damped_Hz"] * c.transit_s
                estimate.update(Sr_c=sr, relative_error=sr / IMPULSE_SR - 1)
            row[signal] = estimate
        answers[label] = row
    return dict(
        reference_Sr_c=IMPULSE_SR, observable="frequency of lift on balance", windows=answers
    )


def transfer(time, values, frequency):
    """Fit mean plus cosine and sine. Return the complex amplitude and residual."""
    t, y = _samples(time, values, 6)
    w = 2 * np.pi * frequency * t
    D = np.column_stack((np.ones_like(t), np.cos(w), np.sin(w)))
    if np.linalg.cond(D) > 1e5:
        raise ValueError("unresolved harmonic samples")
    coeff = np.linalg.lstsq(D, y, rcond=None)[0]
    norm = np.linalg.norm(y - y.mean(axis=0), axis=0)
    return (
        coeff[0],
        coeff[1] - 1j * coeff[2],
        np.linalg.norm(y - D @ coeff, axis=0) / np.maximum(norm, np.finfo(float).eps),
    )


def driven(time, root, tip, frequency):
    """Gain and lag of absolute vertical displacement, with elastic motion."""
    mean, H, res = transfer(time, np.column_stack((root, tip)), frequency)
    if abs(H[0]) < 1e-14:
        raise ValueError("zero root harmonic")
    R = H[1] / H[0]
    return dict(
        root_amplitude_m=abs(H[0]),
        tip_amplitude_m=abs(H[1]),
        gain=abs(R),
        lag_deg=-np.angle(R, deg=True),
        relative_amplitude_m=abs(H[1] - H[0]),
        tip_mean_m=mean[1],
        tip_relative_residual=res[1],
        root_relative_residual=res[0],
    )


def _driven(c, data):
    f = c.motion.frequency_Hz
    t = data["time_s"]
    # Discard the root blend, inlet startup and at least two further cycles.
    start = max(c.motion.rise_s, c.ramp_steps * c.dt)
    available = int(np.floor((t[-1] - start) * f + 1e-10)) - 2
    if available < 2:
        return None
    count = min(available, 10)
    windows = {}
    for name, first, last in [
        ("all", 0, count),
        ("early", 0, count // 2),
        ("late", count // 2, count),
    ]:
        t0 = t[-1] - (count - first) / f
        t1 = t[-1] - (count - last) / f
        keep = (t > t0 + 1e-8 * c.dt) & (t <= t1 + 1e-8 * c.dt)
        x = t[keep]
        root, tip = data["root_z_m"][keep], data["tip_z_m"][keep]
        row = driven(x, root, tip, f)
        phase = t0 + np.arange(1, 24 * (last - first) + 1) / (24 * f)
        row.update(
            first_s=x[0],
            last_s=x[-1],
            samples=len(x),
            cycles=last - first,
            mean_CL=data["CL"][keep].mean(),
            mean_CD=data["CD"][keep].mean(),
            mean_balance_CL=-data["root_force_N"][keep].mean() / c.lift_unit_N,
            near_tip=driven(x, root, data["near_z_m"][keep], f),
            phase_24=driven(
                phase,
                np.interp(phase, t, data["root_z_m"]),
                np.interp(phase, t, data["tip_z_m"]),
                f,
            ),
        )
        windows[name] = row
    reference = None
    if c.rigid:
        reference = dict(gain=1.0, lag_deg=0.0, basis="imposed rigid motion")
    elif c.Sr_c in DRIVE:
        gain, lag, basis = DRIVE[c.Sr_c]
        reference = dict(gain=gain, lag_deg=lag, basis=basis)
    if c.Sr_c == 0.3:
        reference.update(mean_CL=1.02 if c.rigid else 1.09, lift_basis="approximate Fig. 5 reading")
    return dict(Sr_c=c.Sr_c, reference=reference, windows=windows, minimum_experimental_cycles=10)


def compare(c, data, dry_Hz):
    """Evaluate only windows with sufficient accepted physical time."""
    if c.condition == "pulse":
        return _impulse(c, data, dry_Hz)
    return _driven(c, data)
