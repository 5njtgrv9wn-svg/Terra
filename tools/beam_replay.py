"""Replay accepted beam-wing motion through the linear unsteady vortex lattice.

Only the recorded motion drives the replay. The wake advances without a
prescribed gust. The comparison trims ramp, advection, filter and wake margins.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import interpolate, linalg, signal

from terra.beam_history import _mean, _quad, _ratio, _work, accepted_record, native
from terra.output import save_json, sha256


def prescribed(wing, speed, q, v):
    """Compute loads for a kinematically prescribed history at dt=dx/U.

    Hold the first downwash fixed for all negative times, including both
    pressure-history samples and the entire shed wake. The motion and velocity
    are independently supplied. No structural equation is solved in this pass.
    """
    q, v = np.asarray(q, float), np.asarray(v, float)
    if (
        not 0 < speed < np.inf
        or q.ndim != 2
        or q.shape[1] != wing.r
        or v.shape != q.shape
        or not len(q)
        or not np.isfinite(q).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("expected finite coordinate histories and positive speed")
    dt = wing.grid.dx / speed
    depth, n = wing.grid.steps, wing.grid.n
    wake = wing._W
    coeff = wake.sum(axis=1)
    drive = v @ wing.vel.T + speed * (q @ wing.angle.T)
    circulation = linalg.solve(np.eye(n) + coeff[wing.te], drive[0, wing.te])
    y = drive[0] - coeff @ circulation
    tail = np.empty((len(q) + depth, n))
    tail[: depth + 1] = circulation
    previous = last = y[wing.T0]
    force = np.empty_like(q)
    force[0] = -speed * y[wing.R0]
    delayed = wake[:, ::-1].copy().reshape(len(y), -1)
    for i in range(1, len(q)):
        y = drive[i] - delayed @ tail[i : i + depth].ravel()
        tail[i + depth] = y[wing.te]
        current = y[wing.T0]
        force[i] = -speed * y[wing.R0] - (3 * current - 4 * last + previous) / (2 * dt)
        previous, last = last, current
    if not np.isfinite(force).all():
        raise ArithmeticError("nonfinite prescribed-motion UVLM force")
    return force, tail[depth:]


def _force_comparison(stiff, reference, alternative):
    """Use the force norm dual to elastic energy so coordinate scales cancel."""
    L = linalg.cholesky(stiff, lower=True)
    a, b = (linalg.solve_triangular(L, f.T, lower=True) for f in (reference, alternative))
    x, y = np.linalg.norm(a), np.linalg.norm(b)
    delta = np.linalg.norm(a - b)
    return dict(
        error_over_reference=_ratio(delta, x),
        alternative_over_reference=_ratio(y, x),
        cosine=_ratio(np.sum(a * b), x * y),
        rms_error_Nm=np.sqrt(np.mean((reference - alternative) ** 2, axis=0)),
    )


def compare(wing, fields):
    """Work under a single common motion, retaining reset and raw-force controls."""
    q, v, t = fields["q"], fields["qv"], fields["t"]
    dt = (t[-1] - t[0]) / (len(t) - 1)
    E = 0.5 * (_quad(q, wing.K) + _quad(v, wing.M))
    out = dict(
        start_s=t[0],
        end_s=t[-1],
        steps=len(t) - 1,
        dt_s=dt,
        peak_dry_energy_J=E.max(),
        peak_tip_m=np.max(abs(q @ wing.tip_h)),
        peak_pitch_deg=np.rad2deg(np.max(abs(q @ wing.tip_p))),
    )
    for name in ("raw", "exterior_estimate", "uvlm", "reset"):
        F = fields["Q_" + name]
        out[name] = _work(_mean(F) * np.diff(q, axis=0), dt, E)
    # Sampling the accepted trajectory at a longer time step need not
    # preserve the original discrete work identity. Quantify that change.
    loss = dt * _quad(_mean(v), wing.C).sum()
    gap = E[-1] - E[0] + loss - out["exterior_estimate"]["total_J"]
    out.update(
        dry_energy_change_J=E[-1] - E[0],
        damping_J=loss,
        resampled_balance_gap_J=gap,
        relative_resampled_balance_gap=_ratio(gap, E.max()),
    )
    for name, reference, alternative in (
        ("uvlm_vs_exterior", "exterior_estimate", "uvlm"),
        ("uvlm_vs_raw", "raw", "uvlm"),
        ("reset_vs_uvlm", "uvlm", "reset"),
    ):
        f = fields["Q_" + reference]
        g = fields["Q_" + alternative]
        difference = out[alternative]["total_J"] - out[reference]["total_J"]
        out[name] = dict(
            **_force_comparison(wing.K, f, g),
            work_difference_J=difference,
            difference_over_absolute_step_work=_ratio(
                difference, out[reference]["absolute_step_work_J"]
            ),
        )
    return out


def _record(folder):
    return accepted_record(folder, motion="linear")


def _resample(x, time0, dt, kernel, times):
    """Keep the valid convolution only. Cubic sampling preserves a common clock."""
    y = signal.oaconvolve(x, kernel[:, None], mode="valid", axes=0)
    centers = time0 + dt * (np.arange(len(y)) + len(kernel) // 2)
    if times[0] < centers[0] or times[-1] > centers[-1]:
        raise ValueError("insufficient interpolation support")
    return interpolate.CubicSpline(centers, y, axis=0, extrapolate=False)(times)


def replay(
    folder, *, m=12, n=24, wake_chords=20, mirror=False, cutoff_hz=None, start_s=None, end_s=None
):
    """Load an accepted run, prescribe the motion and compare over a quiet window."""
    folder = Path(folder)
    c, beam, count, damping, rec = _record(folder)
    wing = beam.wing(
        m=m,
        n=n,
        wake_chords=wake_chords,
        mirror=mirror,
        count=count,
        rho=c.rho_kg_m3,
        damping=damping,
    )
    step = c.dt
    speed = c.speed_m_s
    chord_time = c.chord_m / speed
    dt = wing.grid.dx / speed
    if c.gust_amplitude_m_s and not c.gust_cycles:
        raise ValueError("a continuous gust has no post-forcing window")
    gust = c.gust_cycles / c.gust_frequency_Hz if c.gust_amplitude_m_s else 0.0
    forcing = max(c.ramp_steps * step, gust)
    transit = (c.clearance[0] + 1 + 2) * chord_time
    # Valid FIR support is needed on either side of every interpolation.
    limit = 0.25 / max(step, dt)
    cutoff = min(2 / chord_time, limit) if cutoff_hz is None else cutoff_hz
    if not 0 < cutoff <= limit:
        raise ValueError("cutoff must be positive and at most half the lower Nyquist frequency")
    half = int(np.ceil(4 / (step * cutoff)))
    margin = (half + 2) * step
    reset = forcing + transit + margin
    earliest = reset + (wing.grid.steps + 3) * dt
    latest = rec["t"][-1] - margin
    if start_s is not None and (not np.isfinite(start_s) or start_s < earliest):
        raise ValueError(f"start must follow forcing, filter and wake trim at {earliest:g} s")
    if end_s is not None and (not np.isfinite(end_s) or end_s > latest):
        raise ValueError(f"end must precede the filter margin at {latest:g} s")
    first = int(np.ceil((earliest if start_s is None else start_s) / step))
    first_t = first * step
    stop = latest if end_s is None else end_s
    intervals = int(np.floor((stop - first_t) / dt))
    # Align the native and lattice histories exactly if a common endpoint
    # exists in the last chord. Otherwise report their sub-step discrepancy.
    for length in range(intervals, max(intervals - m, 0), -1):
        if abs(length * dt / step - round(length * dt / step)) < 1e-7:
            intervals = length
            break
    if intervals < max(16, 3 * m):
        raise ValueError(
            "insufficient post-forcing motion after convection, filtering and wake trim"
        )
    warm = int(np.floor((first_t - margin) / dt))
    time = first_t + np.arange(-warm, intervals + 1) * dt
    last = round(time[-1] / step)
    i_reset = np.searchsorted(time, reset)
    impulse = c.outer_time_scheme == "impulse"
    kernel = signal.firwin(2 * half + 1, cutoff, fs=1 / step, window=("kaiser", 8.6))

    def sample(x, offset=0.0):
        return _resample(x, offset, step, kernel, time)

    q, v = sample(rec["q"]), sample(rec["qv"])
    raw = sample(rec["Q"][1:], 0.5 * step) if impulse else sample(rec["Q"])
    # The diffuse beam used M_dry - M_displaced. Recover its exterior-force
    # estimate by adding the displaced-fluid inertia to the raw reaction.
    md = rec["M_displaced"]
    exterior = raw + sample(rec["qa"]) @ md.T if md.any() else raw
    predicted, shed = prescribed(wing, speed, q, v)
    restarted, _ = prescribed(wing, speed, q[i_reset:], v[i_reset:])
    fields = dict(
        t=time[warm:],
        q=q[warm:],
        qv=v[warm:],
        Q_raw=raw[warm:],
        Q_exterior_estimate=exterior[warm:],
        Q_uvlm=predicted[warm:],
        Q_reset=restarted[warm - i_reset :],
    )
    idx = np.unique(np.linspace(warm, len(time) - 1, 11, dtype=int))
    data = dict(q=q, rate=v, time_s=time, shed_m2_s=shed)
    projected = wing.panels(data, idx, speed, 0.0)[2]
    sl = slice(first, last + 1)
    history = native(
        *[rec[k][sl] for k in ("t", "q", "qv", "qa", "Q")],
        rec["dry_M"],
        md,
        rec["K"],
        rec["C"],
        impulse,
    )
    out = dict(
        source_sha256={
            k: sha256(Path(__file__).resolve().parents[1] / k)
            for k in (
                "tools/beam_replay.py",
                "terra/beam_wing.py",
                "terra/cantilever_flutter.py",
                "terra/flutter.py",
                "terra/vortex.py",
            )
        },
        input_sha256={
            k: sha256(folder / k)
            for k in ("case.json", "coordinates.npz", "status.json", "metadata.json")
        },
        speed_m_s=speed,
        wall=c.wall,
        outer_time_scheme=c.outer_time_scheme,
        displaced_mass=c.displaced_mass,
        beam_shapes=count,
        grid=dict(m=m, n=n, wake_chords=wake_chords, mirror=mirror),
        trim=dict(
            command_end_s=forcing,
            travel_and_margin_s=transit,
            filter_margin_s=margin,
            replay_start_s=time[0],
            reset_s=time[i_reset],
            wake_time_s=wing.grid.steps * dt,
            native_end_offset_s=rec["t"][last] - time[-1],
        ),
        filter=dict(cutoff_Hz=cutoff, taps=len(kernel)),
        sampled_panel_projection_max_error_Nm=np.max(abs(projected - predicted[idx])),
        native=history,
        common=compare(wing, fields),
        later=compare(wing, {k: x[intervals // 5 :] for k, x in fields.items()}),
    )
    return out, fields


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fields", type=Path)
    p.add_argument("--m", type=int, default=12)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--wake-chords", type=int, default=20)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--cutoff-hz", type=float)
    p.add_argument("--start-s", type=float)
    p.add_argument("--end-s", type=float)
    options = vars(p.parse_args())
    out, fields = options.pop("out"), options.pop("fields")
    if fields and fields.resolve() == out.resolve():
        p.error("summary and field paths must differ")
    for dest in (out, fields):
        if dest and dest.exists():
            raise FileExistsError(dest)
    result, arrays = replay(**options)
    if fields:
        fields.parent.mkdir(parents=True, exist_ok=True)
        with fields.open("xb") as f:
            np.savez_compressed(f, **arrays)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(out, result)
    s = result["common"]
    print(
        f"t={s['start_s']:.5g}–{s['end_s']:.5g} s, exterior estimate "
        f"{s['exterior_estimate']['total_J']:.6g} J, UVLM {s['uvlm']['total_J']:.6g} J"
    )


if __name__ == "__main__":
    main()
