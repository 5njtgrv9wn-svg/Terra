"""Phase-averaged bending and twist work on the same tracked sharp-wing poles.

Read the accepted coordinates and the archived grid matches. No new pole
identification, fluid stepping, or critical-speed interpolation is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from terra.beam_history import accepted_record
from terra.output import save_json, sha256
from tools.beam_frequency import _derivative, vortex_force
from tools.beam_tracking import _projection, _range, _selected, _shape
from tools.neutral_mode import _wing

TIP = 1e-5
LATTICES = ((12, 24, 20), (18, 36, 20), (24, 48, 20), (12, 24, 30))
ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("bending_W", "torsion_W", "total_W", "rate_per_s", "bending_per_s", "torsion_per_s")
FORCES = ("fitted", "on_pole", "required", "uvlm", "periodic")


def _complex(name, values):
    return {name + "_real": values.real, name + "_imag": values.imag}


def _check(x, expected, field):
    if not np.allclose(x, expected, atol=2e-11, rtol=1e-8):
        raise ValueError(f"{field} inconsistent with grid study")


def recover(d, fit):
    """Refit q, v and Q at every frozen pole simultaneously, in native coordinates."""
    target = _selected(fit)
    if target is None:
        raise ValueError("no reciprocal match for work check")
    i, n = fit["match"]["index"], len(fit["poles"])
    sl = slice(*np.searchsorted(d["t"], [fit["start_s"] - 1e-12, fit["end_s"] + 1e-12]))
    t = d["t"][sl]
    if len(t) != fit["samples"]:
        raise ValueError("inconsistent sample count")
    _check([t[0], t[-1], t.mean()], [fit["start_s"], fit["end_s"], fit["center_s"]], "clock")
    tau = t - fit["center_s"]
    poles = [p["growth_per_s"] + 2j * np.pi * p["frequency_Hz"] for p in fit["poles"]]
    z = np.exp(np.outer(tau, poles))
    B = np.column_stack((np.ones_like(t), tau, z.real, -z.imag))
    values = np.column_stack([d[k][sl] for k in ("q", "qv", "Q")])
    coef, _, _ = _projection(B, values)
    a, v, f = np.split(coef[2 + i] + 1j * coef[2 + n + i], 3)
    if "q_real" in target:
        _check(a, _shape(target), "complex displacement")
    return dict(**_complex("q", a), **_complex("velocity", v), **_complex("Q", f))


def power(a, v, f, mass, stiff):
    """Common phase average at fixed amplitude. Positive power loads the beam."""
    energy = 0.25 * (np.vdot(v, mass @ v) + np.vdot(a, stiff @ a)).real
    if not energy > 0 or len(a) % 2 or not np.isfinite(f).all():
        raise ValueError("expected nonzero bending/torsion coordinates")
    y = (v.conj() * f).reshape(2, -1).sum(axis=1)
    return dict(
        energy_J=energy,
        bending_W=y[0].real / 2,
        torsion_W=y[1].real / 2,
        total_W=y.sum().real / 2,
        rate_per_s=y.sum().real / (4 * energy),
        bending_per_s=y[0].real / (4 * energy),
        torsion_per_s=y[1].real / (4 * energy),
        cross_magnitude_W=abs(y) / 2,
        force_minus_velocity_deg=[np.angle(q, deg=True) if q else None for q in y],
    )


def dry(a, D, mass, stiff):
    """Check the undamped pole balance and equal/opposite offset-inertia transfer."""
    k = len(a) // 2
    if np.any(stiff[:k, k:]) or np.any(stiff[k:, :k]):
        raise ValueError("dry split requires uncoupled flexural and torsional stiffness")
    v = D * a
    required = (stiff + D**2 * mass) @ a
    row = power(a, v, required, mass, stiff)
    # Half of each real cross-energy term is assigned to each family.
    weights = (a.conj() * ((stiff + abs(D) ** 2 * mass) @ a)).real.reshape(2, -1).sum(axis=1)
    rate = 0.5 * D.real * weights
    cross = np.vdot(a[:k], mass[:k, k:] @ a[k:])
    transfer = -0.5 * D.imag * abs(D) ** 2 * cross.imag
    scale = 2 * row["energy_J"]
    _check(row["rate_per_s"], D.real, "exact Newmark rate")
    _check(
        np.asarray([row["bending_W"], row["torsion_W"]]) / scale,
        (rate + np.array([transfer, -transfer])) / scale,
        "offset-inertia split",
    )
    row.update(growth_terms_W=rate, bending_to_torsion_W=transfer)
    return row


def torsion_change(x, y):
    """Exact symmetric difference of |Z| cos(phi). Neither factor changes first."""
    r, s = x["cross_magnitude_W"][1], y["cross_magnitude_W"][1]
    if not r or not s:
        return None
    a, b = x["torsion_W"] / r, y["torsion_W"] / s
    return dict(phase_W=0.5 * (s + r) * (b - a), magnitude_W=0.5 * (a + b) * (s - r))


def _mode(signal, fit, wing, dt):
    target = _selected(fit)
    s = target["growth_per_s"] + 2j * np.pi * target["frequency_Hz"]
    a, v, f = [
        np.asarray(signal[name + "_real"]) + 1j * np.asarray(signal[name + "_imag"])
        for name in ("q", "velocity", "Q")
    ]
    if any(x.shape != (8,) or not np.isfinite(x).all() for x in (a, v, f)):
        raise ValueError("expected eight finite cantilever amplitudes")
    if "q_real" in target:
        _check(a, _shape(target), "archived shape")
    m, k, tip = wing.M, wing.K, wing.tip_p
    theta = tip @ a
    if abs(theta) <= 1e-12 * np.linalg.norm(a):
        raise ValueError("tip twist too small to normalize")
    a, v, f = (x * (TIP / theta) for x in (a, v, f))
    D = _derivative(s, dt)
    measured = power(a, v, f, m, k)
    _check(measured["rate_per_s"], target["work_rate_per_s"], "fitted power")

    def norm(x, m):
        return np.vdot(x, m @ x).real ** 0.5

    ki = np.linalg.inv(k)
    expected = (k + D**2 * m) @ a
    _check(norm(f - expected, ki) / norm(expected, ki), target["force_mismatch_Kinv"], "force fit")
    _check(norm(v - D * a, m) / norm(D * a, m), target["velocity_mismatch_M"], "velocity fit")
    required = dry(a, D, m, k)
    on_pole = power(a, D * a, f, m, k)
    return dict(
        frequency_Hz=target["frequency_Hz"],
        growth_per_s=s.real,
        tip_before_normalization_rad=abs(theta),
        **_complex("q", a),
        **_complex("velocity", v),
        **_complex("Q", f),
        fitted=measured,
        on_pole=on_pole,
        required=required,
    )


def replay(wing, speed, dt, row, *, periodic=False):
    """Prescribe the dry Newmark velocity and use the lattice's own wake clock."""
    a = _shape(row)
    s = (0 if periodic else row["growth_per_s"]) + 2j * np.pi * row["frequency_Hz"]
    force = vortex_force(wing, speed, dt, s, a)
    v = _derivative(s, dt) * a
    return dict(power(a, v, force, wing.M, wing.K), **_complex("Q", force))


def _extract(root, archive):
    signals = {}
    for name, row in archive["inputs"].items():
        folder = root / row["folder"]
        if not all(
            sha256(folder / file) == row["sha256"][file]
            for file in (
                "case.json",
                "status.json",
                "metadata.json",
                "history.csv",
                "summary.json",
                "coordinates.npz",
            )
        ):
            raise ValueError(f"{name} input digest mismatch")
        c, _, _, damping, d = accepted_record(folder, motion="linear")
        if c.outer_time_scheme != "endpoint" or c.displaced_mass or c.wall != "sharp" or damping:
            raise ValueError("expected undamped sharp-wall endpoint release")
        _check(c.speed_m_s, row["speed_m_s"], "release speed")
        _check(c.dt, row["dt_s"], "native step")
        for field in ("dry_M", "K"):
            _check(d[field], archive[field], field)
        signals[name] = {}
        for i, sweep in enumerate(archive["sweeps"]):
            fit = sweep["stations"].get(name, {})
            if _selected(fit) is not None:
                signals[name][str(i)] = recover(d, fit)
        del d
    return signals


def _summary(rows):
    return {model: {k: _range(r[model][k] for r in rows) for k in CHANNELS} for model in FORCES}


def _terms(x):
    return {k: x[k] for k in CHANNELS}


def _drive(wing, speed, dt, shape, pole):
    path = dict(shape, frequency_Hz=pole["frequency_Hz"], growth_per_s=pole["growth_per_s"])
    return _terms(replay(wing, speed, dt, path))


def evaluate(archive, signals):
    """Run every frozen-pole comparison at the native step and common twist."""
    inputs = archive["inputs"]
    sweeps = archive["sweeps"]
    anchor = archive["anchor"]
    (nominal,) = [i for i, s in enumerate(sweeps) if s["nominal"]]
    speed = inputs[anchor]["speed_m_s"]
    if anchor != "U16" or not np.isclose(speed, 24.96312, rtol=1e-11, atol=0):
        raise ValueError("expected the 90% speed and uniform 16/c reference")
    if set(inputs) != set(signals):
        raise ValueError("inconsistent grid list")
    wing = _wing(*LATTICES[0])
    _check(wing.M, archive["dry_M"], "dry inertia")
    _check(wing.K, archive["K"], "dry stiffness")
    rows = {}
    for name, grid in inputs.items():
        _check(grid["speed_m_s"], speed, "matched speed")
        dt = grid["dt_s"]
        matched = [
            i for i, s in enumerate(sweeps) if _selected(s["stations"].get(name, {})) is not None
        ]
        if set(signals[name]) != set(map(str, matched)) or nominal not in matched:
            raise ValueError(f"{name} missing matched amplitudes or reference pole")
        rows[name] = {}
        for i in matched:
            fit = sweeps[i]["stations"][name]
            r = _mode(signals[name][str(i)], fit, wing, dt)
            r["uvlm"] = replay(wing, speed, dt, r)
            r["periodic"] = replay(wing, speed, dt, r, periodic=True)
            rows[name][i] = r

    result = {}
    base = rows[anchor][nominal]
    for name, series in rows.items():
        ref = series[nominal]
        dt = inputs[name]["dt_s"]

        # Hold the lattice and native D clock fixed inside each two-by-two
        # control. Vary the complex shape or exponent, retaining unit phase.
        result[name] = dict(
            matched=len(series),
            nominal=ref,
            ranges=_summary(series.values()),
            controls=dict(
                anchor_shape_and_pole=_drive(wing, speed, dt, base, base),
                anchor_shape=_drive(wing, speed, dt, base, ref),
                anchor_pole=_drive(wing, speed, dt, ref, base),
            ),
            panels=[],
        )
    del wing
    for m, n, wake in LATTICES[1:]:
        trial = _wing(m, n, wake)
        for name, grid in inputs.items():
            r = replay(trial, speed, grid["dt_s"], rows[name][nominal])
            result[name]["panels"].append(dict(m=m, n=n, wake_chords=wake, **_terms(r)))
        del trial
    pairs = {}
    for key in archive["pairs"]:
        a, b = key.split("->")
        common = [i for i, s in enumerate(sweeps) if s["pairs"][key]["consistent"]]
        shifts = [
            {
                model: {k: rows[b][i][model][k] - rows[a][i][model][k] for k in CHANNELS}
                for model in FORCES
            }
            for i in common
        ]
        changes = {i: torsion_change(rows[a][i]["fitted"], rows[b][i]["fitted"]) for i in common}
        pairs[key] = dict(
            matched=len(shifts),
            ranges=_summary(shifts),
            fitted_torsion_change=dict(
                nominal=changes.get(nominal),
                ranges={
                    k: _range(v[k] for v in changes.values() if v is not None)
                    for k in ("phase_W", "magnitude_W")
                },
            ),
        )
    return dict(tip_rad=TIP, lattice=LATTICES[0], grids=result, second_minus_first=pairs)


def _digest(signals):
    text = json.dumps(signals, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def audit(source, grids, *, stored=False):
    grids = Path(grids)
    archive = json.loads(grids.read_text())
    if archive.get("kind") != "sharp-beam-grid-tracking":
        raise ValueError("expected a tracked 90% grid comparison")
    digest = sha256(grids)
    if stored:
        old = json.loads(Path(source).read_text())
        signals = old["amplitudes"]
        if (
            old.get("kind") != "sharp-mode-work"
            or old.get("tracking_sha256") != digest
            or old["amplitudes_sha256"] != _digest(signals)
        ):
            raise ValueError("different tracking inputs or altered amplitudes")
    else:
        signals = _extract(Path(source), archive)
        signals = {
            k: {s: {ch: x.tolist() for ch, x in row.items()} for s, row in by_fit.items()}
            for k, by_fit in signals.items()
        }
    return dict(
        kind="sharp-mode-work",
        tracking_sha256=digest,
        amplitudes_sha256=_digest(signals),
        source_sha256={
            file: sha256(ROOT / file)
            for file in (
                "tools/beam_mode_work.py",
                "tools/beam_tracking.py",
                "tools/beam_frequency.py",
                "tools/neutral_mode.py",
                "terra/vortex.py",
                "terra/beam_history.py",
                "terra/beam_wing.py",
                "terra/cantilever_flutter.py",
                "terra/flutter.py",
                "cases/beam-wing.json",
            )
        },
        amplitudes=signals,
        **evaluate(archive, signals),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "source", type=Path, help="release parent directory, or work study with --stored"
    )
    ap.add_argument("--stored", action="store_true", help="replay the saved fitted amplitudes")
    ap.add_argument("--grids", type=Path, default=ROOT / "docs/studies/beam-tracking-grids.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.out.exists():
            ap.error("--out must be new")
        report = audit(args.source, args.grids, stored=args.stored)
        save_json(args.out, report)
        for name, row in report["grids"].items():
            for source in FORCES:
                p = row["nominal"][source]
                print(
                    f"{name} {source:8s} bending {p['bending_W'] * 1e9:+8.3f}, "
                    f"torsion {p['torsion_W'] * 1e9:+8.3f}, total {p['total_W'] * 1e9:+8.3f} nW"
                )
    except (KeyError, OSError, ValueError, TypeError, np.linalg.LinAlgError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
