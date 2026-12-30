"""Signal processing for FSI2. All reference values are SI, including tip motion."""

from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len, rfft

# Midrange, half range, dominant frequency. See docs/flag-dynamic.md.
REVISED = {
    "tip_x_m": (-0.01485, 0.01270, 3.86),
    "tip_z_m": (0.00130, 0.08170, 1.93),
    "drag_N_m": (215.06, 77.65, 3.86),
    "lift_N_m": (0.61, 237.8, 1.93),
}
ORIGINAL = {
    "tip_x_m": (-0.01458, 0.01244, 3.8),
    "tip_z_m": (0.00123, 0.08060, 2.0),
    "drag_N_m": (208.83, 73.75, 3.8),
    "lift_N_m": (0.88, 234.2, 2.0),
}
QUANTITIES = (*REVISED, "raw_drag_N_m", "raw_lift_N_m")
SIGNALS = (
    "time_s",
    *QUANTITIES,
    "iterations",
    "ratio",
    "slip_rms_m_s",
    "mass_flux_imbalance",
)


def _peak(x, dt):
    """Dominant non-DC frequency with local log-spectral quadratic interpolation."""
    if np.ptp(x) == 0.0:
        return 0.0
    n = next_fast_len(8 * len(x), real=True)
    spectrum = np.abs(rfft(np.hanning(len(x)) * (x - x.mean()), n=n))
    i = np.argmax(spectrum[1:]) + 1
    delta = 0.0
    if i < len(spectrum) - 1:
        a, b, c = np.log(np.maximum(spectrum[i - 1 : i + 2], 1e-300))
        if 2 * b > a + c:
            delta = 0.5 * (c - a) / (2 * b - a - c)
    return (i + delta) / (dt * n)


def _cycle_statistics(time, values, crossings):
    lows, highs = [], []
    edge_values = np.interp(crossings, time, values)
    edges = np.searchsorted(time, crossings)
    for k, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        interior = values[left:right]
        lows.append(min(edge_values[k], interior.min(), edge_values[k + 1]))
        highs.append(max(edge_values[k], interior.max(), edge_values[k + 1]))
    return 0.5 * (np.array(highs) + lows), 0.5 * (np.array(highs) - lows)


def _spread(x):
    return float(np.ptp(x) / x.mean()) if x.mean() > 0 else None


def _score(key, mid, amplitude, frequency, targets):
    reference_mid, reference_amp, reference_hz = targets[key]
    mid_tol = 0.10 * abs(reference_mid) if key in ("tip_x_m", "drag_N_m") else 0.05 * reference_amp
    offset = mid - reference_mid
    amplitude_error = amplitude / reference_amp - 1
    frequency_error = frequency / reference_hz - 1
    return dict(
        reference_midrange=reference_mid,
        reference_amplitude=reference_amp,
        reference_frequency_Hz=reference_hz,
        midrange_error=offset,
        amplitude_error=amplitude - reference_amp,
        frequency_error_Hz=frequency - reference_hz,
        amplitude_relative_error=amplitude_error,
        frequency_relative_error=frequency_error,
        midrange_tolerance=mid_tol,
        midrange_pass=bool(abs(offset) <= mid_tol),
        amplitude_pass=bool(abs(amplitude_error) <= 0.10),
        frequency_pass=bool(abs(frequency_error) <= 0.05),
    )


def comparison(**signals):
    """Measure six complete vertical cycles, with no phase choice or force filtering."""
    t = signals["time_s"]
    if len(t) == 0 or any(
        signals[k].shape != t.shape or not np.isfinite(signals[k]).all() for k in SIGNALS
    ):
        raise ValueError("FSI2 needs complete finite signals at all accepted times")
    dt = float(t[-1] / len(t))
    if dt <= 0 or not np.allclose(t, dt * np.arange(1, len(t) + 1), atol=1e-12, rtol=1e-12):
        raise ValueError("FSI2 requires equally spaced accepted steps from rest")
    z = signals["tip_z_m"]
    start = np.searchsorted(t, max(2.0, t[-1] - 8.0))
    summary = dict(
        reference="Turek–Hron FSI2",
        duration_s=t[-1],
        horizon_reached=bool(t[-1] + 0.5 * dt >= 35.0),
        steps=len(t),
        mean_iterations=signals["iterations"].mean(),
        max_iterations=int(signals["iterations"].max()),
        max_ratio=signals["ratio"].max(),
        all_steps_converged=bool(np.all((signals["iterations"] >= 2) & (signals["ratio"] <= 1))),
        max_abs_tip_z_m=np.max(np.abs(z)),
        settled=False,
        passed=False,
        status="insufficient complete cycles",
    )
    if start >= len(t):
        return summary
    center = 0.5 * (z[start:].max() + z[start:].min())
    i = np.flatnonzero((z[start:-1] > center) & (z[start + 1 :] <= center)) + start
    if len(i) < 7:
        return summary
    i = i[-7:]
    crossings = t[i] + dt * (z[i] - center) / (z[i] - z[i + 1])
    periods = np.diff(crossings)
    if periods.min() < 8 * dt:
        return summary
    left, right = np.searchsorted(t, crossings[[0, -1]])
    window = slice(left, right)
    slip = signals["slip_rms_m_s"][window]
    imbalance = signals["mass_flux_imbalance"][window]
    period_spread = _spread(periods)
    settled = (
        summary["all_steps_converged"]
        and period_spread <= 0.05
        and slip.mean() < 0.01
        and abs(imbalance.mean()) < 0.01
    )
    metrics = {}
    matches = True
    for key in QUANTITIES:
        mid, amp = _cycle_statistics(t, signals[key], crossings)
        hz = _peak(signals[key][window], dt)
        spread = _spread(amp)
        name = key.removeprefix("raw_")
        revised = _score(name, mid[-1], amp[-1], hz, REVISED)
        original = _score(name, mid[-1], amp[-1], hz, ORIGINAL)
        if key in REVISED:
            settled = (
                settled and spread is not None and spread <= (0.05 if key == "tip_z_m" else 0.10)
            )
            matches = matches and all(
                revised[k] for k in ("midrange_pass", "amplitude_pass", "frequency_pass")
            )
        metrics[key] = dict(
            midrange=mid[-1],
            amplitude=amp[-1],
            frequency_Hz=hz,
            relative_amplitude_range=spread,
            cycle_amplitudes=amp,
            cycle_midranges=mid,
            revised=revised,
            original=original,
        )
    passed = bool(summary["horizon_reached"] and settled and matches)
    summary.update(
        status="passed"
        if passed
        else ("short run" if not summary["horizon_reached"] else "outside criteria"),
        passed=passed,
        settled=bool(settled),
        agreement=bool(matches),
        vertical_crossings_s=crossings,
        period_relative_range=period_spread,
        vertical_crossing_frequency_Hz=1.0 / periods.mean(),
        mean_slip_rms_m_s=slip.mean(),
        mean_mass_flux_imbalance=imbalance.mean(),
        max_abs_mass_flux_imbalance=np.abs(imbalance).max(),
        metrics=metrics,
    )
    return summary
