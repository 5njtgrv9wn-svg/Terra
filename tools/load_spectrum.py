"""High-frequency force diagnostic on accepted flow history samples."""

import numpy as np

from tools.free_wing import AFTER


def spectrum(a, dt):
    """Untapered energy (Parseval) and a tapered frequency for a real, scalar signal."""
    a = np.asarray(a, float)
    if a.ndim != 1 or len(a) < 16 or not np.isfinite(a).all() or not 0 < dt < np.inf:
        raise ValueError("need finite scalar series, sample interval and 16 or more values")
    mean = a.mean()
    x = a - mean
    n = len(x)
    f = np.fft.rfftfreq(n, dt)
    power = abs(np.fft.rfft(x) / n) ** 2
    power[1 : (n + 1) // 2] *= 2
    var = x @ x / n
    if not np.isclose(np.sum(power), var, rtol=1.0e-11, atol=1.0e-30):
        raise ValueError("inconsistent time and frequency energy")
    # Integer bins include the 80%-of-Nyquist edge exactly. A Hann taper can
    # mix the highest positive and negative bins of an odd-length record.
    # Report both maxima and use only the untapered transform for variance.
    high = power[5 * np.arange(len(f)) >= 2 * n].sum()
    peak = int(np.argmax(power[1:])) + 1
    tapered = int(np.argmax(np.abs(np.fft.rfft(x * np.hanning(n)))[1:])) + 1
    return dict(
        mean=mean,
        rms=np.sqrt(var),
        nyquist_Hz=0.5 / dt,
        dominant_Hz=f[peak] if var > 1.0e-24 else None,
        hann_peak_Hz=f[tapered] if var > 1.0e-24 else None,
        rms_above_80pct_Nyquist=np.sqrt(high),
        variance_share_above_80pct_Nyquist=high / var if var > 1.0e-24 else None,
        lag_one=np.dot(x[:-1], x[1:]) / np.sqrt((x[:-1] @ x[:-1]) * (x[1:] @ x[1:]))
        if var > 1.0e-24 and min(x[:-1] @ x[:-1], x[1:] @ x[1:]) > 0
        else None,
    )


def late_signals(x, dt):
    mask = x["time_s"] >= AFTER
    channels = ("CL", "CD", "CM", "upstream_z_m_s", "wake_z_m_s", "pitch_deg")
    return {key: spectrum(x[key][mask], dt) for key in channels if key in x}
