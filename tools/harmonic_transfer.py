"""Complex lift and moment of the prescribed section, with an independent thin-plate limit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import jv, yv

from terra.output import save_json, sha256
from tools.grid_phase import CHORD, PIVOT, close, history, read_json, section
from tools.harmonic_section import (
    MOTIONS,
    B,
    inertia_load,
    interior,
    kinematics,
    matrix,
    resultant,
    trajectory,
)

GENERALIZED = np.diag([-0.5, 1.0])
MIX = np.asarray(MOTIONS["both"])


def thin_plate(k, pivot=PIVOT):
    """[CL, CM at pivot] per unit [h/b, theta] for the exp(+i omega t) convention."""
    if not np.isfinite([k, pivot]).all() or k < 0 or not 0 <= pivot <= 1:
        raise ValueError("invalid reduced frequency or pivot")
    if k:
        h0 = jv(0, k) - 1j * yv(0, k)
        h1 = jv(1, k) - 1j * yv(1, k)
        wake = h1 / (h1 + 1j * h0)
    else:
        wake = 1.0
    a, d = 2 * pivot - 1, 1j * k
    downwash = np.array([d, 1 + (0.5 - a) * d])
    lift = np.array([d**2, d - a * d**2])
    moment = np.array([a * d**2, -(0.5 - a) * d - (0.125 + a**2) * d**2])
    return np.pi * np.array(
        [lift + 2 * wake * downwash, 0.5 * moment + (0.5 + a) * wake * downwash]
    )


def work(load, orbit):
    """Signed work per cycle / (pi * dynamic pressure * area * chord * amplitude^2)."""
    return np.vdot(orbit, GENERALIZED @ load).imag


def complex_data(z):
    return dict(real=z.real, imag=z.imag, magnitude=abs(z), phase_deg=np.angle(z, deg=True))


def transfer(load):
    """Separate pure and cross contributions on H=0.5 cos, theta=sin."""
    a = GENERALIZED @ load
    direct = np.diag(a).imag
    total = work(load @ MIX, MIX)
    cross = total - direct @ abs(MIX) ** 2
    return dict(
        coefficients=complex_data(load),
        heave=direct[0],
        pitch=direct[1],
        mixed=total,
        cross=cross,
        work_eigenvalues=np.linalg.eigvalsh((a - a.conj().T) / (2j)),
    )


def project(values, period, amplitude):
    """Exact discrete quadrature on complete periods, first sample at step 1."""
    if period < 4 or len(values) % period or not len(values) or not amplitude > 0:
        raise ValueError("need complete cycles and positive amplitude")
    ph = 2 * np.pi * np.arange(1, period + 1) / period
    basis = np.sin(ph) + 1j * np.cos(ph)
    rows = np.asarray(values).reshape(-1, period, 2)
    return 2 * np.einsum("n,cnj->cj", basis, rows) / (period * amplitude)


def mixed_range(heave, pitch):
    """Range over all independent late-cycle choices, including unequal indices."""
    estimates = [work(MIX[0] * h + MIX[1] * p, MIX) for h in heave[-3:] for p in pitch[-3:]]
    return [min(estimates), max(estimates)]


def residual_spectrum(residual, dt, speed):
    """Exploratory spectral bins of the late mean- and fundamental-free signals."""
    size = len(residual)
    if size % 3 or residual.shape != (size, 2) or size < 12:
        raise ValueError("expected three complete residual periods")
    spectrum = abs(np.fft.rfft(residual * np.hanning(size)[:, None], axis=0)) ** 2
    peak = spectrum.argmax(axis=0)
    frequency = peak / (size * dt)
    return dict(
        resolution_Hz=1 / (size * dt),
        frequency_Hz=frequency,
        cycles_per_step=frequency * dt,
        Strouhal_chord=frequency * CHORD / speed,
        cycle_rms=np.sqrt(np.mean(residual.reshape(3, -1, 2) ** 2, axis=1)),
    )


def occupancy(mesh, test, q):
    """Count sharp sites from the inverse rigid transform, independent of cut links."""
    scale = test.n / CHORD
    upper = mesh.points[mesh.indices[:, 0, -1]] * scale
    lower = mesh.points[mesh.indices[:, 0, 0]] * scale
    close(upper[:, 0], lower[:, 0], "section abscissae")
    close(upper[:, 2], -lower[:, 2], "symmetric section thickness")
    pivot = PIVOT * test.n
    # The maximum rigid point displacement is bounded by pitch times
    # radius plus the vertical translation. Include one cell on either
    # side of the chord and all half-integer rows that could lie inside.
    radius = np.hypot(upper[:, 0] - pivot, upper[:, 2]).max()
    motion = abs(q[:, 1]).max() * radius + abs(test.offset) + test.n / 2 * abs(q[:, 0]).max()
    if motion >= 1:
        raise ValueError("orbit exceeds the section counting box")
    depth = int(np.ceil(upper[:, 2].max() + motion))
    dx, dz = np.meshgrid(
        np.arange(-1, test.n + 2) - pivot, np.arange(-depth, depth) + 0.5 - test.offset
    )
    dx, dz = dx.ravel(), dz.ravel()
    sites = np.zeros((len(q), 2), dtype=int)
    last = None
    for i in range(0, len(q), 512):
        run = q[i : i + 512]
        cs, sn = np.cos(run[:, 1:]), np.sin(run[:, 1:])
        z = dz + (test.n / 2) * run[:, :1]
        local_x = cs * dx - sn * z + pivot
        local_z = sn * dx + cs * z
        half = np.interp(local_x, upper[:, 0], upper[:, 2], left=-1, right=-1)
        inside = abs(local_z) < half
        sites[i : i + len(run), 0] = inside.sum(axis=1)
        if last is None:
            last = inside[0]
        sites[i : i + len(run), 1] = np.count_nonzero(
            np.diff(np.vstack([last, inside]), axis=0), axis=1
        )
        last = inside[-1]
    return sites.T


def static_curve(pairs, events, test):
    """Conditional translation-only projection on the centered heave orbit.

    The input is the odd part of the static section data. At a row threshold
    use the levels immediately on either side, never a slope across the jump.
    """
    if test.offset != 0:
        raise ValueError("no two-sided static measurements around shifted height")
    data = sorted(pairs, key=lambda p: p["d"])
    x = np.array([0.0] + [p["d"] for p in data])
    y = np.array([[0.0, 0.0]] + [[p["CL"], p["CM_ea"]] for p in data])
    amplitude = test.amplitude * test.n / 2
    if x[-1] < amplitude or np.any(np.diff(x) <= 0):
        raise ValueError("insufficient static height coverage")
    # A continuous-phase quadrature avoids an odd number of steps introducing
    # a small artificial imaginary part into an instantaneous static law.
    phase = (np.arange(8192) + 0.5) * (np.pi / 2 / 8192)
    height = amplitude * np.sin(phase)
    interp = np.column_stack([np.interp(height, x, a) for a in y.T])
    gains = []
    for choice in ("center", "lower", "upper"):
        branch = interp.copy()
        for event in events:
            d = event["d"]
            j = np.searchsorted(x, d)
            if not 0 < j < len(x):
                raise ValueError("static row change not bracketed")
            step = dict(center=d, lower=x[j - 1], upper=x[j])[choice]
            mask = (height > x[j - 1]) & (height < x[j])
            branch[mask] = y[j - 1 + (height[mask] >= step).astype(int)]
        # Positive h is downward, so the sampled section moves to negative d.
        gains.append(-2 * (np.sin(phase) @ branch) / (len(phase) * test.amplitude))
    return dict(
        inner_slope_gain=-0.5 * test.n * y[1] / x[1],
        harmonic_gain=gains[0],
        bracket_gains=gains[1:],
        mixed_work=0.5 * gains[0][1],
    )


def column(path, test, sources):
    cfg = test.config()
    s = section(cfg["section"])
    status = read_json(path / "status.json")
    if status["status"] != "complete" or status["samples"] != test.steps or test.pilot:
        raise ValueError(f"require completed production record in {path.name}")
    if read_json(path / "case.json") != cfg:
        raise ValueError(f"case mismatch in {path.name}")
    md, summary = (read_json(path / (name + ".json")) for name in ("metadata", "summary"))
    if md["astra"] != json.loads(json.dumps(s.flow_options)) or summary["steps"] != test.steps:
        raise ValueError(f"mismatched lattice or step count in {path.name}")
    for key in ("driver_sha256", "source_sha256", "astra_sha256"):
        if not md[key] or sources.setdefault(key, md[key]) != md[key]:
            raise ValueError(f"mismatched source or solver in {path.name}")
    x, digest = history(path, test.steps, s.dt)
    if sha256(path / "samples.npz") != summary["samples_sha256"]:
        raise ValueError("changed force samples")
    force_scale = 0.5 * s.rho_kg_m3 * s.speed_m_s**2 * CHORD * s.dx
    moment_scale = force_scale * CHORD
    period = test.period
    omega = 2 * np.pi / (s.dt * period)
    close(md["frequency_Hz"] * 2 * np.pi, omega, "frequency")
    close(md["area_m2"], CHORD * s.dx, "section area")
    q, v, a = (array[1:] for array in trajectory(test, s.dt))
    close(x["h_m"], B * q[:, 0], "heave")
    close(x["theta_rad"], q[:, 1], "pitch")
    raw = np.column_stack((x["lift_N"], x["moment_Nm"]))
    # Independent sign and moment-arm checks from nodal load samples.
    mesh = s.structural_geometry
    with np.load(path / "samples.npz", allow_pickle=False) as data:
        close(data["points"], mesh.points, "nodal coordinates")
        ids = data["step"] - 1
        close(ids, np.linspace(1, test.steps, 9, dtype=int) - 1, "saved steps")
        if data["force"].shape != (len(ids), *mesh.points.shape):
            raise ValueError("incomplete force samples")
        for index, f in zip(ids, data["force"]):
            pos, vel = kinematics(mesh.points, q[index], v[index])
            close(resultant(pos, f, q[index, 0]), raw[index], "lift or pitch moment")
            close(
                np.sum(f * vel) * s.dt / moment_scale, x["ib_body_J"][index] / moment_scale, "power"
            )
    norm = np.array([force_scale, moment_scale])
    reg = raw / norm
    correction = np.zeros_like(reg)
    if test.method != "sharp":
        correction = inertia_load(interior(mesh, s.rho_kg_m3), q, v, a) / norm
    coeff = reg + correction
    power = np.sum((reg @ GENERALIZED) * v, axis=1)
    close(power * s.dt, x["ib_body_J"] / moment_scale, "SI work and moment sign")
    late = slice(-3 * period, None)
    amp = test.amplitude
    harmonics = project(coeff[-5 * period :], period, amp)
    mid = harmonics[:2].mean(axis=0)
    last = harmonics[2:].mean(axis=0)
    uncorrected = project(reg[late], period, amp).mean(axis=0)
    orbit = np.array(MOTIONS[test.motion])
    unit = np.pi * moment_scale * amp**2
    measured = x["ib_body_J"][late].sum() / (3 * unit)
    close(work(uncorrected, orbit), measured, "harmonic work")
    close(work(last, orbit), measured, "inertial work over closed cycles")
    ph = np.arange(1, period * 3 + 1) * (2 * np.pi / period)
    predicted = amp * (np.sin(ph[:, None]) * last.real + np.cos(ph[:, None]) * last.imag)
    residual = coeff[late] - coeff[late].mean(axis=0) - predicted
    shift = np.exp(1j * np.pi / period)
    report = dict(
        name=path.name,
        history_sha256=digest,
        samples_sha256=summary["samples_sha256"],
        sampled=summary["sampled"],
        mean=coeff[late].mean(axis=0),
        mean_CD=x["drag_N"][late].mean() / force_scale,
        interior_gain=complex_data(last - uncorrected),
        residual_rms_per_amplitude=np.sqrt(np.mean(residual**2, axis=0)) / amp,
        residual_spectrum=residual_spectrum(residual, s.dt, s.speed_m_s),
        residual_fraction=np.linalg.norm(residual, axis=0)
        / np.linalg.norm(coeff[late] - coeff[late].mean(axis=0), axis=0),
        gain=complex_data(last),
        cycle_gain=dict(real=harmonics.real, imag=harmonics.imag),
        work=measured,
        cycle_work=np.array([work(v, orbit) for v in harmonics]),
        raw_mean_J_per_cycle=measured * unit,
        direct_wall_work=x["wall_work_J"][late].sum() / (3 * unit),
        half_step_work=[work(last / shift, orbit), work(last * shift, orbit)],
    )
    if test.method == "sharp":
        expected, switches = occupancy(mesh, test, q)
        close(x["solid_sites"], expected, "sharp interior count")
        close(x["covered"] + x["uncovered"], switches, "sharp site switches")
        close(x["covered"] - x["uncovered"], np.diff(expected, prepend=expected[0]), "switch signs")
        changes = x["covered"][late] + x["uncovered"][late]
        report.update(
            switched_sites=changes.sum(),
            steps_with_switch=np.count_nonzero(changes),
            fallback_links=x["fallback"][late].sum(),
            peak_provisional_mass_error_kg=abs(x["mass_error_kg"][late]).max(),
        )
    else:
        report["mean_slip_m_s"] = x["slip_rms_m_s"][late].mean()
    return report, last, mid, harmonics


def audit(root, grid, markers):
    """Require the entire prescribed-motion set. Never infer a missing force history."""
    static = {(r["n"], r["speed"], r["wall"]): r for r in read_json(grid)["groups"]}
    kernels = read_json(markers)
    sources, rows, groups = {}, {}, []
    tests = matrix()
    columns = {}
    for name, test in tests.items():
        tag = name.split("-")[0]
        report, late, previous, cycles = column(root / name, test, sources)
        rows[name] = report
        columns.setdefault((tag, test.method), {})[test.motion] = (late, previous, cycles)
    for (tag, method), motion in columns.items():
        test = tests[f"{tag}-{method}-pitch"]
        s = section(test.config()["section"])
        f = 1 / (s.dt * test.period)
        k = 2 * np.pi * f * B / test.speed
        h, p = motion["heave"], motion["pitch"]
        now, prior = (np.column_stack(parts) for parts in zip(h[:2], p[:2]))
        data = dict(
            tag=tag,
            method=method,
            n=test.n,
            speed=test.speed,
            amplitude=test.amplitude,
            offset_dx=-test.offset,
            period_steps=test.period,
            frequency_Hz=f,
            k=k,
            measured=transfer(now),
            previous=transfer(prior),
            theory=transfer(thin_plate(k)),
            mixed_cycle_range=mixed_range(h[2], p[2]),
        )
        if test.offset == 0:
            if method == "sharp":
                fixed = static[test.n, test.speed, "sharp"]
                pairs, events = fixed["pairs"], fixed["events"]
            else:
                fixed = kernels["groups"][f"{test.n}-{test.speed}"]["kernels"][method]
                pairs, events = fixed["paired"], []
            bias = static_curve(pairs, events, test)
            prior_pairs = [
                dict(d=p["d"], CL=p["CL"] - p["drift_CL"], CM_ea=p["CM_ea"] - p["drift_CM_ea"])
                for p in pairs
            ]
            bias["prior_harmonic_gain"] = static_curve(prior_pairs, events, test)["harmonic_gain"]
            data["translation_only"] = bias
            data["mixed_minus_translation"] = data["measured"]["mixed"] - bias["mixed_work"]
        if "both" in motion:
            direct, previous, _ = motion["both"]
            data["combined"] = dict(
                measured=work(direct, MIX),
                previous=work(previous, MIX),
                relative_load_error=np.linalg.norm(direct - now @ MIX) / np.linalg.norm(direct),
                absolute_component_error=abs(direct - now @ MIX),
                superposition_error=work(direct - now @ MIX, MIX),
            )
        groups.append(data)
    return dict(
        groups=groups,
        records=rows,
        rows=["CL", "CM_ea"],
        columns=["heave / semichord (down)", "pitch (rad, nose up)"],
        phase="imag(amplitude * exp(+i omega t)), displacement amplitude is real for sine",
        work_unit="pi * 0.5 * rho * U^2 * S * c * amplitude^2",
        grid_phase_sha256=sha256(grid),
        marker_study_sha256=sha256(markers),
        sources=sources,
    )


def main():
    root = Path(__file__).resolve().parents[1] / "docs/studies"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--grid", type=Path, default=root / "grid-phase.json")
    parser.add_argument("--markers", type=Path, default=root / "marker.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    report = audit(args.runs, args.grid, args.markers)
    save_json(args.out, report)
    if args.plot:
        from tools.harmonic_transfer_plot import draw

        draw(report, args.plot)


if __name__ == "__main__":
    main()
