"""Check a linear beam release by frequency, signed work and prescribed exponential motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg, optimize, signal

from terra.beam_wing import _stations
from terra.output import save_json, sha256
from terra.response import envelope, pencil
from tools.beam_replay import accepted_record, native


def _mean(x):
    return 0.5 * (x[1:] + x[:-1])


def _ratio(x, y):
    return float(x / y) if y else None


def signed_spectrum(force, dq, dt, stiff, cuts, *, hann=False):
    """One-sided work co-spectrum. Both arguments refer to the same intervals."""
    f, dx = np.asarray(force), np.asarray(dq)
    if (
        f.ndim != 2
        or f.shape != dx.shape
        or len(f) < 4
        or f.shape[1] % 2
        or not np.isfinite(f).all()
        or not np.isfinite(dx).all()
        or not 0 < dt < np.inf
    ):
        raise ValueError("expected finite, paired interval loads and displacement increments")
    n, r = f.shape
    k = r // 2
    window = np.hanning(n)[:, None] if hann else np.ones((n, 1))
    freq = np.fft.rfftfreq(n, dt)
    factors = np.full(len(freq), 2.0 / n)
    factors[0] = 1.0 / n
    if not n % 2:
        factors[-1] = 1.0 / n
    F = np.fft.rfft(window * f, axis=0)
    X = np.fft.rfft(window * dx, axis=0)
    work = factors[:, None] * (F * X.conj()).real
    # A dual strain energy norm makes this independent of coordinate scaling.
    dual = linalg.solve_triangular(linalg.cholesky(stiff, lower=True), F.T, lower=True)
    power = factors * np.sum(abs(dual) ** 2, axis=0)
    w = (window**2 * dx * f).sum(axis=1)
    peaks = signal.find_peaks(power)[0]
    strongest = peaks[np.argsort(power[peaks])[::-1][:4]]

    def split(mask):
        parts = np.sum(work[mask], axis=0)
        return dict(
            total_J=parts.sum(),
            bending_J=parts[:k].sum(),
            torsion_J=parts[k:].sum(),
            fraction_of_net=_ratio(parts.sum(), w.sum()),
            fraction_of_absolute_step_work=_ratio(parts.sum(), np.sum(abs(w))),
            force_rms_fraction=_ratio(np.sqrt(power[mask].sum()), np.sqrt(power.sum())),
        )

    return dict(
        resolution_Hz=freq[1],
        nyquist_Hz=0.5 / dt,
        total_J=work.sum(),
        parseval_error_J=work.sum() - w.sum(),
        absolute_step_work_J=np.sum(abs(w)),
        force_peaks=[
            dict(
                bin_Hz=freq[j],
                force_rms_fraction=_ratio(np.sqrt(power[j]), np.sqrt(power.sum())),
                work_J=work[j].sum(),
            )
            for j in strongest
        ],
        above=[
            # Bins exactly on the cutoff belong to the lower band. Keep that
            # convention when two clocks differ by a few floating point ulps.
            dict(cut_Hz=float(x), **split(freq > x * (1 + 1e-12)))
            for x in sorted(set(cuts))
            if 0 < x < 0.5 / dt * (1 - 1e-12)
        ],
    )


def _spectra(f, dq, dt, stiff, cuts):
    return {
        name: signed_spectrum(f, dq, dt, stiff, cuts, hann=taper)
        for name, taper in (("rectangular", False), ("hann_squared", True))
    }


def _extrema(t, x, sl):
    """Independent period control for the low-frequency cantilever motion."""
    dt = t[1] - t[0]
    cutoff = min(30.0, 0.2 / dt)
    filt = signal.butter(6, cutoff, fs=1 / dt, output="sos")
    y = signal.sosfiltfilt(filt, x)[sl]
    freq = []
    if np.ptp(y) > 1e-13 * max(1.0, np.max(abs(y))):
        for sign in (1.0, -1.0):
            idx = signal.find_peaks(sign * y, distance=1 / (cutoff * dt))[0]
            freq.extend(1.0 / np.diff(t[sl][idx]))
    return dict(
        cutoff_Hz=cutoff,
        periods=len(freq),
        median_Hz=np.median(freq) if freq else None,
        range_Hz=[min(freq), max(freq)] if freq else None,
    )


def _basis(tau, s):
    z = np.exp(s * tau)
    return np.column_stack((np.ones_like(tau), tau, z.real, -z.imag))


def _channel_fit(t, x):
    fit = envelope(t, x)
    if fit is not None:
        fit["descriptive"] = (
            not fit["at_bound"] and fit["cycles"] >= 4 and fit["relative_fit_error"] < 0.2
        )
    return fit


def _project(B, x):
    coeff = linalg.lstsq(B, x, lapack_driver="gelsy")[0]
    return coeff[2] + 1j * coeff[3], x - B @ coeff


def fit_motion(t, q, stiff):
    """Fit drift and one exponential by variable projection in the K norm."""
    duration = t[-1] - t[0]
    tau = (t - t.mean()) / duration
    y = q @ linalg.cholesky(stiff, lower=True)
    detrended = signal.detrend(y, axis=0)
    norm = np.linalg.norm(detrended)
    if norm <= 1e-13 * max(1.0, np.linalg.norm(y)):
        return None
    spectrum = np.fft.rfft(detrended * np.hanning(len(t))[:, None], axis=0)
    j = 1 + np.argmax(np.sum(abs(spectrum[1:]) ** 2, axis=1))
    f0 = j * (len(t) - 1) / len(t)
    upper = min(f0 + 1.5, (len(t) - 1) * 0.4999)
    if f0 < 2.5 or upper <= f0:
        return None

    def residual(z):
        B = _basis(tau, z[0] + 2j * np.pi * z[1])
        return _project(B, y)[1].ravel() / norm

    fit = optimize.least_squares(
        residual, [0.0, f0], bounds=([-8, f0 - 1.5], [8, upper]), gtol=1e-11
    )
    s = (fit.x[0] + 2j * np.pi * fit.x[1]) / duration
    A = _project(_basis(t - t.mean(), s), q)[0]
    error = np.linalg.norm(fit.fun)
    return (
        s,
        A,
        dict(
            frequency_Hz=s.imag / (2 * np.pi),
            growth_per_s=s.real,
            cycles=fit.x[1],
            residual_K=error,
            descriptive=bool(
                fit.success and not fit.active_mask.any() and fit.x[1] >= 4 and error < 0.2
            ),
            at_bound=bool(fit.active_mask.any()),
            converged=bool(fit.success),
            seed_Hz=f0 / duration,
            center_s=t.mean(),
            q_real=A.real,
            q_imag=A.imag,
        ),
    )


def _derivative(s, dt):
    return 2 * np.tanh(0.5 * s * dt) / dt


def vortex_force(wing, speed, dt_native, s, A):
    """Exact exponential response to the *native* velocity on the lattice clock."""
    dt = wing.grid.dx / speed
    if abs(s.imag) * dt >= np.pi or -s.real * dt * wing.grid.steps > 200:
        raise ValueError("exponent outside lattice or wake resolution")
    lag = np.exp(-s * dt)
    W = np.einsum("ijk,j->ik", wing._W, lag**wing._lag)
    drive = (speed * wing.angle + _derivative(s, dt_native) * wing.vel) @ A
    te = linalg.solve(np.eye(wing.grid.n) + W[wing.te], drive[wing.te])
    y = drive - W @ te
    rate = (1 - lag) * (3 - lag) / (2 * dt)
    return -speed * y[wing.R0] - rate * y[wing.T0]


def phase_work(tau, s, A, Q, energy):
    """Separate phase-independent and endpoint-sensitive work on a pure exponential."""
    z = np.exp(s * tau)
    step = np.vdot(_mean(z), np.diff(z))
    d = A.conj() * Q
    # Re(dz A) dot Re(z_avg Q) contains two terms. The second telescopes.
    radial = 0.5 * step.real * d.real
    angular = 0.5 * step.imag * d.imag
    boundary = 0.25 * ((z[-1] ** 2 - z[0] ** 2) * A * Q).real
    work = radial + angular + boundary
    k = len(A) // 2
    pr = 0.5 * s.real * np.sum(d.real)
    pa = 0.5 * s.imag * np.sum(d.imag)
    return dict(
        phase_mean_J=np.sum(radial + angular),
        boundary_J=np.sum(boundary),
        window_J=work.sum(),
        bending_J=work[:k].sum(),
        torsion_J=work[k:].sum(),
        growth_power_W=pr,
        quadrature_power_W=pa,
        total_power_W=pr + pa,
        power_over_twice_energy_per_s=_ratio(pr + pa, 2 * energy),
        cycle_J=np.pi * d.imag.sum() if s.real == 0 else None,
    )


def _closure(wing, speed, t, q, v, force):
    fit = fit_motion(t, q, wing.K)
    if fit is None:
        return None
    s, A, result = fit
    tau = t - t.mean()
    dt = (t[-1] - t[0]) / (len(t) - 1)
    # For impulse loads, solve for the equivalent endpoint amplitude by
    # fitting the averaged basis, never by shifting interval loads half a step.
    B = _basis(tau, s)
    measured, remainder = _project(_mean(B), force)
    vfit, dv = _project(B, v)
    D = _derivative(s, dt)
    R = linalg.cholesky(wing.M, lower=True)
    L = linalg.cholesky(wing.K, lower=True)
    h, p = A @ wing.tip_h, A @ wing.tip_p
    strain = (A.conj() * (wing.K @ A)).real

    def dual(x):
        return np.linalg.norm(linalg.solve_triangular(L, x.T, lower=True))

    result.update(
        velocity_residual_M=_ratio(
            np.linalg.norm(dv @ R), np.linalg.norm(signal.detrend(v, axis=0) @ R)
        ),
        velocity_amplitude_mismatch_M=_ratio(
            np.linalg.norm((vfit - D * A) @ R), np.linalg.norm((D * A) @ R)
        ),
        force_residual_dual=_ratio(dual(remainder), dual(signal.detrend(force, axis=0))),
        force_real_Nm=measured.real,
        force_imag_Nm=measured.imag,
        tip_amplitude_m=abs(h),
        pitch_amplitude_rad=abs(p),
        tip_chord_pitch_over_plunge=_ratio(2 * wing.b * abs(p), abs(h)),
        tip_pitch_minus_down_deg=np.angle(p * h.conjugate(), deg=True) if h and p else None,
        bending_elastic_fraction=_ratio(strain[: len(A) // 2].sum(), strain.sum()),
    )

    def energy(p):
        return 0.25 * np.vdot(A, (abs(_derivative(p, dt)) ** 2 * wing.M + wing.K) @ A).real

    required = (D**2 * wing.M + D * wing.C + wing.K) @ A
    E = energy(s)
    result["phase_mean_dry_energy_J"] = E

    def row(Q):
        return dict(
            **phase_work(tau, s, A, Q, E),
            mismatch_vs_required=_ratio(dual(Q - required), dual(required)),
        )

    result["required"] = row(required)
    result["exterior_fit"] = row(measured)
    lattice_dt = wing.grid.dx / speed
    if abs(s.imag) * lattice_dt < np.pi and -s.real * lattice_dt * wing.grid.steps <= 200:
        result["vortex_exponential"] = row(vortex_force(wing, speed, dt, s, A))
        p = 1j * s.imag
        result["vortex_periodic"] = phase_work(
            tau, p, A, vortex_force(wing, speed, dt, p, A), energy(p)
        )
    return result


def dry_projection(wing, t, q, v, force):
    """Project the recorded response, preserving work in the dry eigenbasis."""
    w2, phi = linalg.eigh(wing.K, wing.M)
    x, rate = (y @ (wing.M @ phi) for y in (q, v))
    E = 0.5 * (w2 * x**2 + rate**2)
    avg = _mean(E).mean(axis=0)
    dx = np.diff(x, axis=0)
    work = np.sum(dx * (force @ phi), axis=0)
    loss = np.sum(dx * (_mean(v) @ (wing.C @ phi)), axis=0)
    gap = E[-1] - E[0] + loss - work
    # A dry modal component can oscillate far from its own dry frequency.
    fft = np.fft.rfft(np.hanning(len(t))[:, None] * signal.detrend(x, axis=0), axis=0)
    bins = np.fft.rfftfreq(len(t), t[1] - t[0])
    peak = bins[1 + np.argmax(abs(fft[1:]), axis=0)]
    first = fit_motion(t, x[:, :2], np.diag(w2[:2]))
    return dict(
        dry_Hz=np.sqrt(w2) / (2 * np.pi),
        motion_peak_bin_Hz=[f if e > 0 else None for f, e in zip(peak, avg)],
        mean_energy_J=avg,
        mean_energy_fraction=avg / avg.sum() if avg.sum() else None,
        exterior_work_J=work,
        damping_J=loss,
        balance_gap_J=gap,
        first_two_fit=first[2] if first is not None else None,
    )


def _common_fields(path, summary, wing, cuts):
    ref = summary["common"]
    n = ref["steps"] + 1
    force_keys = ["exterior_estimate", "uvlm"]
    with np.load(path, allow_pickle=False) as d:
        t, q, v = d["t"], d["q"], d["qv"]
        loads = {k: d["Q_" + k] for k in force_keys}
    target = np.linspace(ref["start_s"], ref["end_s"], n)
    if (
        t.shape != (n,)
        or not np.allclose(t, target, rtol=0, atol=1e-10)
        or any(x.shape != (n, wing.r) or not np.isfinite(x).all() for x in (q, v, *loads.values()))
    ):
        raise ValueError("fields do not match the replay clock or coordinates")
    E = 0.5 * ((q @ wing.K * q).sum(axis=1) + (v @ wing.M * v).sum(axis=1))
    if not np.isclose(E.max(), ref["peak_dry_energy_J"], rtol=1e-10, atol=1e-20):
        raise ValueError("replay energy mismatch")
    out = dict(sha256=sha256(path))
    for k in force_keys:
        parts = np.diff(q, axis=0) * _mean(loads[k])
        if not np.allclose(parts.sum(axis=0), ref[k]["by_coordinate_J"], rtol=1e-9, atol=1e-20):
            raise ValueError("replay work mismatch")
    loads["difference"] = loads["uvlm"] - loads["exterior_estimate"]
    for k, f in loads.items():
        out[k] = _spectra(_mean(f), np.diff(q, axis=0), ref["dt_s"], wing.K, cuts)
    return out


def audit(folder, *, start_s=None, end_s=None, replay=None, fields=None):
    """Use a replay's exact window and settings, or a native post-forcing interval."""
    folder = Path(folder)
    c, beam, count, damping, rec = accepted_record(folder, motion="linear")
    inputs = {
        k: sha256(folder / k)
        for k in ("case.json", "coordinates.npz", "status.json", "metadata.json")
    }
    if c.gust_amplitude_m_s and not c.gust_cycles:
        raise ValueError("a continuous gust has no post-forcing window")
    gust = c.gust_cycles / c.gust_frequency_Hz if c.gust_amplitude_m_s else 0
    step, speed = c.dt, c.speed_m_s
    transit = c.chord_m / speed
    earliest = max(c.ramp_steps * step, gust) + (c.clearance[0] + 3) * transit
    grid = dict(m=12, n=24, wake_chords=20, mirror=False)
    cutoff = min(2 / transit, 0.25 / max(step, transit / grid["m"]))
    if replay is not None:
        if start_s is not None or end_s is not None:
            raise ValueError("a replay already specifies the window")
        summary = json.loads(Path(replay).read_text())
        if summary["input_sha256"] != inputs:
            raise ValueError("replay from a different run")
        start_s, end_s = [summary["native"][k] for k in ("start_s", "end_s")]
        grid, cutoff = summary["grid"], summary["filter"]["cutoff_Hz"]
        lattice_step = transit / grid["m"]
        common = summary["common"]
        if (
            summary["outer_time_scheme"] != c.outer_time_scheme
            or summary["wall"] != c.wall
            or summary["displaced_mass"] != c.displaced_mass
            or summary["beam_shapes"] != count
            or not 0 < cutoff <= 0.25 / max(step, lattice_step) * (1 + 1e-12)
            or not np.isclose(summary["speed_m_s"], speed, atol=0, rtol=1e-12)
            or not np.isclose(common["dt_s"], lattice_step, atol=0, rtol=1e-10)
            or not np.isclose(start_s, common["start_s"], atol=1e-10, rtol=0)
            or not np.isclose(
                common["end_s"] - start_s, common["steps"] * lattice_step, atol=1e-10, rtol=0
            )
            or abs(end_s - common["end_s"]) > step * 0.50001
        ):
            raise ValueError("replay settings or clocks disagree with the trajectory")
    elif fields is not None:
        raise ValueError("fields require a replay summary")
    start_s = earliest if start_s is None else start_s
    end_s = rec["t"][-1] if end_s is None else end_s
    if not earliest <= start_s < end_s <= rec["t"][-1] + 1e-9 * step:
        raise ValueError("select a post-forcing interval inside the accepted run")
    sl = slice(int(np.ceil(start_s / step - 1e-9)), 1 + int(np.floor(end_s / step + 1e-9)))
    t, q, v, a, f = (rec[k][sl] for k in ("t", "q", "qv", "qa", "Q"))
    if len(t) < 48:
        raise ValueError("at least 48 samples are required")
    wing = beam.wing(**grid, count=count, rho=c.rho_kg_m3, damping=damping)
    impulse = c.outer_time_scheme == "impulse"
    md = rec["M_displaced"]
    balance = native(t, q, v, a, f, wing.M, md, wing.K, wing.C, impulse)
    if replay is not None and not np.isclose(
        balance["exterior_estimate"]["total_J"],
        summary["native"]["exterior_estimate"]["total_J"],
        rtol=1e-10,
        atol=1e-20,
    ):
        raise ValueError("replay native work mismatch")
    applied = f[1:] if impulse else _mean(f)
    acceleration = np.diff(v, axis=0) / step if impulse else _mean(a)
    force = applied + acceleration @ md.T
    cuts = [22.0, 50.0, 100.0, cutoff, 0.5 * speed / wing.grid.dx]
    channels = dict(tip_down_m=rec["q"] @ wing.tip_h, pitch_rad=rec["q"] @ wing.tip_p)
    y = np.linspace(0, beam.span, c.shape[1] + 1)
    _, theta, slope, _, _ = _stations(y, beam, count)
    rotation = np.hypot(q[:, :count] @ slope.T, q @ theta.T).max(axis=1)
    out = dict(
        input_sha256=inputs,
        source_sha256={
            k: sha256(Path(__file__).resolve().parents[1] / k)
            for k in (
                "tools/beam_frequency.py",
                "tools/beam_replay.py",
                "terra/beam_wing.py",
                "terra/cantilever_flutter.py",
                "terra/response.py",
                "terra/vortex.py",
                "terra/flutter.py",
            )
        },
        replay_sha256=sha256(replay) if replay is not None else None,
        speed_m_s=speed,
        grid=grid,
        beam_shapes=count,
        outer_time_scheme=c.outer_time_scheme,
        wall=c.wall,
        displaced_mass=c.displaced_mass,
        cutoff_Hz=cutoff,
        earliest_s=earliest,
        peak_rotation_deg=np.degrees(rotation.max()),
        native=balance,
        dry_projection=dry_projection(wing, t, q, v, force),
        work_spectrum=_spectra(force, np.diff(q, axis=0), step, wing.K, cuts),
        channels={
            name: dict(envelope=_channel_fit(t, x[sl]), extrema=_extrema(rec["t"], x, sl))
            for name, x in channels.items()
        },
        pencil=pencil(t, {k: x[sl] for k, x in channels.items()}),
        fit=_closure(wing, speed, t, q, v, force),
    )
    if fields is not None:
        out["common"] = _common_fields(Path(fields), summary, wing, cuts)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--fields", type=Path)
    p.add_argument("--start-s", type=float)
    p.add_argument("--end-s", type=float)
    p.add_argument("--out", type=Path, required=True)
    options = vars(p.parse_args())
    dest = options.pop("out")
    if dest.exists():
        raise FileExistsError(dest)
    result = audit(**options)
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_json(dest, result)
    report = result["fit"]
    if report is None:
        print("No resolved exponential fit")
    else:
        print(
            f"Joint fit {report['frequency_Hz']:.5g} Hz, {report['growth_per_s']:+.5g}/s, "
            f"K residual {report['residual_K']:.3g}, peak rotation "
            f"{result['peak_rotation_deg']:.4g} deg, descriptive={report['descriptive']}"
        )


if __name__ == "__main__":
    main()
