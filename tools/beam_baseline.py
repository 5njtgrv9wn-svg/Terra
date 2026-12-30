"""Subtract the complete no-gust trajectory on the same linear cantilever.

The two fluids evolve independently. This is a finite difference of two
solutions, not a second flow solve or a claim of linearized aerodynamics.
"""

from __future__ import annotations

import numpy as np

from terra.response import envelope
from tools.beam_replay import _record, native


def common_path(pulse, quiet):
    """Only the three gust inputs may differ in an otherwise matched release."""
    return pulse.get("gust_amplitude_m_s", 0) > 0 and quiet == dict(
        pulse, gust_frequency_Hz=0, gust_cycles=0, gust_amplitude_m_s=0
    )


def difference(first, second):
    """Use the same structural coordinates, operator and accepted-state clock."""
    same = ("t", "dry_M", "M_displaced", "K", "C")
    if not all(np.array_equal(first[k], second[k]) for k in same):
        raise ValueError("different clock or structural matrices in gust comparison")
    result = {k: first[k] for k in same}
    for key in ("q", "qv", "qa", "Q"):
        x, y = first[key], second[key]
        if x.ndim != 2 or y.shape != x.shape or len(x) != len(result["t"]):
            raise ValueError("expected aligned beam trajectories")
        result[key] = x - y
    return result


def measures(pulse, quiet):
    """Uncentred norms keep a persistent bias visible at the same physical times."""
    delta = pulse - quiet
    x = np.linalg.norm(pulse)
    y = np.linalg.norm(quiet)
    return dict(
        forced_peak=np.max(abs(pulse)),
        unforced_peak=np.max(abs(quiet)),
        difference_peak=np.max(abs(delta)),
        unforced_over_forced=y / x if x else None,
        cosine=(pulse @ quiet) / (x * y) if x and y else None,
    )


def compare(first, second, h, reference, *, impulse):
    """Check incremental load work on the actual difference of structural motions."""
    delta = difference(first, second)
    t = delta["t"][1:]
    if (
        not np.array_equal(t, h["time_s"])
        or not np.array_equal(t, reference["time_s"])
        or not np.any(h["gust_m_s"])
        or np.any(reference["gust_m_s"])
    ):
        raise ValueError("expected synchronized gust and no-gust histories")
    fields = (
        "tip_z_m",
        "tip_axis_z_m",
        "twist_deg",
        "CL",
        "CM",
        "clamp_flexure_Nm",
        "clamp_torsion_Nm",
    )
    windows = []
    for start, end in ((0.0, 0.25), (0.25, 0.80), (0.80, 1.15), (1.15, np.inf)):
        i, j = np.searchsorted(t, [start + 1e-12, end + 1e-12], side="right")
        if i >= j:
            raise ValueError("empty time interval in gust comparison")
        windows.append(
            dict(
                start_s=t[i],
                end_s=t[j - 1],
                signals={k: measures(h[k][i:j], reference[k][i:j]) for k in fields},
            )
        )
    after = np.searchsorted(t, 0.35 - 1e-12)
    d = {}
    for k in fields:
        x, y = h[k][after:], reference[k][after:]
        d[k] = measures(x, y)
        if k in ("tip_z_m", "twist_deg"):
            d[k].update(fit=envelope(t[after:], x - y))
    # Prefix one state so the first work increment ends at the first displayed time.
    result = native(
        *(delta[k][after:] for k in ("t", "q", "qv", "qa", "Q")),
        *(delta[k] for k in ("dry_M", "M_displaced", "K", "C")),
        impulse,
    )
    for k in ("raw", "exterior_estimate"):
        if result[k]["peak_balance_error_J"] > 1e-15 + 1e-8 * result[k]["peak_energy_J"]:
            raise ValueError("incremental force does not reproduce difference energy")
    return dict(
        windows=windows,
        start_s=t[after],
        end_s=t[-1],
        post_pulse=d,
        difference_work=result,
    )


def pair(gust, quiet, history):
    c, _, _, _, first = _record(gust)
    _, _, _, _, second = _record(quiet)
    return compare(
        first,
        second,
        history(gust / "history.csv", c.steps),
        history(quiet / "history.csv", c.steps),
        impulse=c.outer_time_scheme == "impulse",
    )
