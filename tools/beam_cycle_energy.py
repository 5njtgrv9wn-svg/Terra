"""Measure work and amplitude growth between matched twist phases of a sharp-wall release."""

from __future__ import annotations

import numpy as np


def _cross(t, y, sign):
    """Use both endpoints. A true sign change through one exact zero counts once."""
    a = sign * y
    i = np.flatnonzero((a[:-1] < 0) & (a[1:] > 0))
    f = -a[i] / (a[i + 1] - a[i])
    exact = (a == 0) & np.r_[True, a[:-1] < 0] & np.r_[a[1:] > 0, True]
    return np.sort(np.r_[t[i] + f * (t[i + 1] - t[i]), t[exact]])


def _series(t, y, e, work):
    t, y, e, work = (np.asarray(v, dtype=float) for v in (t, y, e, work))
    if (
        t.ndim != 1
        or len(t) < 4
        or t.shape != y.shape
        or e.shape != t.shape
        or work.shape != t[1:].shape
        or not all(np.isfinite(v).all() for v in (t, y, e, work))
        or np.min(np.diff(t)) <= 0
        or np.min(e) < 0
    ):
        raise ValueError(
            "expected finite phase, nonnegative endpoint energy and step work in time order"
        )
    w = np.r_[0.0, np.cumsum(work)]
    error = float(np.max(abs((e - e[0]) - w)))
    scale = float(e.max())
    if not np.isfinite(w).all() or not scale > 0 or error / scale > 1e-8:
        raise ValueError("inconsistent net work and energy")
    return t, y, e, w, error / scale


def matched(t, twist, energy, net_work, frequency_Hz):
    """Compare both half-cycle origins with all usable periods retained.

    Interpolate energy and the cumulative work at the same instant. A perfect
    single pole has E(t+T)/E(t)=exp(2*g*T), even if energy ripples within T.
    The fixed-window tests always stand. Return a reason if this supplementary
    comparison is ambiguous or absent.
    """
    if not np.isfinite(frequency_Hz) or frequency_Hz <= 0:
        raise ValueError("expected a positive reference frequency")
    t, y, e, w, residual = _series(t, twist, energy, net_work)
    result = dict(balance=residual)
    for sign, key in [(1, "rising"), (-1, "falling")]:
        z = _cross(t, y, sign)
        row = dict(crossings=len(z))
        result[key] = row
        if len(z) < 5:
            row["reason"] = "fewer than four periods"
            continue
        dt = np.diff(z)
        if np.any(abs(dt * frequency_Hz - 1) > 0.10):
            row["reason"] = "irregular or inconsistent crossing intervals"
            continue
        a = np.interp(z, t, e)
        if np.min(a) <= 0:
            row["reason"] = "zero phase energy"
            continue
        b = np.interp(z, t, w)
        rate = np.diff(np.log(a)) / (2 * dt)
        row.update(
            start_s=z[0],
            end_s=z[-1],
            cycles=len(rate),
            net_J=b[-1] - b[0],
            initial_J=a[0],
            final_J=a[-1],
            frequency_Hz=len(rate) / (z[-1] - z[0]),
            log_growth_per_s=(np.log(a[-1]) - np.log(a[0])) / (2 * (z[-1] - z[0])),
            period_range_per_s=[rate.min(), rate.max()],
            peak_cycle_defect_J=abs(np.diff(a) - np.diff(b)).max(),
            periods_s=dt,
            cycle_growth_per_s=rate,
        )
    return result


def phase_checks(h, rec, start, end, frequency_Hz):
    """Scope this check to the undamped, sharp, endpoint-load duration experiment."""
    if np.any(rec["M_displaced"]) or np.any(rec["C"]):
        raise ValueError("duration checks assume no displaced mass or damping")
    t = h["time_s"]
    i, j = np.searchsorted(t, [start - 1e-12, end + 1e-12])
    if frequency_Hz is None:
        return dict(reason="no twist fit")
    return matched(
        t[i:j],
        h["twist_deg"][i:j],
        h["kinetic_J"][i:j] + h["elastic_J"][i:j],
        h["work_J"][i + 1 : j],
        frequency_Hz,
    )
