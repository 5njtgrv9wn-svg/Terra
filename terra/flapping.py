"""Post-ramp zero crossings, stationarity and power for the square flag."""

from __future__ import annotations

import numpy as np


def cycles(t, z, *, after=0.0, drag=None, lift=None, work=None):
    """Last six complete positive-going zero-crossing intervals, in SI scale L=U=1."""
    t, z = np.asarray(t), np.asarray(z)
    if (
        t.ndim != 1
        or t.shape != z.shape
        or len(t) < 2
        or not np.isfinite([t, z]).all()
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(after)
    ):
        raise ValueError("need increasing times and finite displacements")
    for a in [drag, lift, work]:
        if a is not None and (np.shape(a) != t.shape or not np.isfinite(a).all()):
            raise ValueError("synchronized finite load and work histories required")
    i = np.nonzero((z[:-1] <= 0) & (z[1:] > 0))[0]
    cross = t[i] - z[i] * (t[i + 1] - t[i]) / (z[i + 1] - z[i])
    use = cross >= after
    cross, i = cross[use], i[use]
    rows = []
    for j in range(max(0, len(i) - 7), len(i) - 1):
        a, b = i[j : j + 2]
        crop = slice(a + 1, b + 1)
        q = z[crop]
        row = dict(
            start_s=cross[j],
            end_s=cross[j + 1],
            period_s=cross[j + 1] - cross[j],
            intervals=b - a,
            excursion=np.ptp(q),
            midrange=0.5 * (q.max() + q.min()),
        )
        if drag is not None:
            row.update(mean_CD=float(np.mean(drag[crop])), amplitude_CD=0.5 * np.ptp(drag[crop]))
        if lift is not None:
            row.update(mean_CL=float(np.mean(lift[crop])), amplitude_CL=0.5 * np.ptp(lift[crop]))
        if work is not None:
            row.update(work_J=float(np.sum(work[crop])))
        rows.append(row)
    out = dict(complete_cycles=max(0, len(i) - 1), cycles=rows, settled=False, passed=False)
    if len(rows) != 6 or min(r["intervals"] for r in rows) < 16:
        out["reason"] = "need six post-ramp cycles with at least sixteen intervals each"
        return out
    stable = True
    for key in ["period_s", "excursion"]:
        x = np.array([r[key] for r in rows])
        if min(x) <= 1.0e-8:
            out["reason"] = "motion too small to resolve"
            return out
        dev = np.max(abs(x / x.mean() - 1))
        drift = abs(x[:3].mean() - x[-3:].mean()) / x.mean()
        out[key] = dict(
            mean=float(x.mean()),
            minimum=float(x.min()),
            maximum=float(x.max()),
            relative_deviation=dev,
            relative_drift=drift,
        )
        stable = bool(stable and dev <= 0.05 and drift <= 0.03)
    out["settled"] = stable
    if not stable:
        out["reason"] = "period or excursion still varies"
    out["St"] = 1 / out["period_s"]["mean"]

    def errors(amp, f):
        return dict(
            relative_excursion_error=out["excursion"]["mean"] / amp - 1,
            relative_frequency_error=out["St"] / f - 1,
        )

    target = errors(0.812, 0.263)
    out.update(flag1=target, flag2=errors(0.806, 0.266))
    out["passed"] = bool(
        stable
        and abs(target["relative_excursion_error"]) <= 0.10
        and abs(target["relative_frequency_error"]) <= 0.05
    )
    return out
