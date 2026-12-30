"""Check phase averaging, offset-inertia exchange and forced pole replay."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.output import save_json, sha256
from tools.beam_mode_work import (
    TIP,
    _complex,
    _digest,
    _mode,
    audit,
    dry,
    power,
    recover,
    replay,
    torsion_change,
)
from tools.beam_tracking import _shape
from tools.neutral_mode import _wing


@pytest.mark.parametrize("sigma", [-0.6, 0.0, 1.3])
def test_power_is_phase_average_of_newmark_work_and_closes_inertia(sigma):
    M = np.array([[1.2, 0.25], [0.25, 0.9]])
    K = np.diag([48.0, 86.0])
    dt = 0.01
    lag = np.exp((sigma + 9j) * dt)
    D = 2 * (lag - 1) / (dt * (lag + 1))
    A = np.array([1.0, -0.4j])
    V = D * A
    Q = K @ A + M @ (D * V)
    r = dry(A, D, M, K)
    # Normalize the midpoint phase so that the mean of both endpoint
    # phasors has unit amplitude. Average exact increment work, coordinatewise.
    z = 2 * np.exp(0.5j * np.pi * np.arange(4))[:, None] / (lag + 1)
    dq = ((lag - 1) * z * A).real
    average_force = 0.5 * ((lag + 1) * z * Q).real
    values = np.mean(dq * average_force, axis=0) / dt
    np.testing.assert_allclose(values, [r["bending_W"], r["torsion_W"]], atol=1e-12)
    assert r["rate_per_s"] == pytest.approx(D.real, abs=1e-12)
    assert r["bending_per_s"] + r["torsion_per_s"] == pytest.approx(D.real, abs=1e-12)
    scaled = dry(-5j * A, D, M, K)
    for name in ("bending_per_s", "torsion_per_s"):
        assert scaled[name] == pytest.approx(r[name])
    assert r["bending_to_torsion_W"] > 0
    if sigma == 0:
        assert abs(values.sum()) < 1e-11
        assert r["bending_to_torsion_W"] == pytest.approx(values[0])
    assert dry(A, D, np.diag(np.diag(M)), K)["bending_to_torsion_W"] == 0
    with pytest.raises(ValueError, match="uncoupled"):
        dry(A, D, M, K + 1)


def test_magnitude_and_phase_changes_sum_and_do_not_depend_on_order():
    A = np.array([1, 1j])

    def resolve(size, angle):
        Q = np.array([1, 2 * size * 1j * np.exp(1j * angle)])
        return power(A, A, Q, np.eye(2), np.eye(2))

    x, y = resolve(2, np.pi), resolve(4, np.pi / 3)
    d = torsion_change(x, y)
    assert d["phase_W"] == pytest.approx(4.5)
    assert d["magnitude_W"] == pytest.approx(-0.5)
    assert sum(d.values()) == pytest.approx(y["torsion_W"] - x["torsion_W"])
    assert torsion_change(y, x) == pytest.approx({k: -v for k, v in d.items()})
    assert torsion_change(x, resolve(0, 0)) is None


def test_recovery_refits_all_pairs_on_unfiltered_endpoints():
    t = np.arange(1601) / 1200
    start, end = 113, 1291
    center = t[start : end + 1].mean()
    tau = t - center
    poles = np.array([-1.7 + 2j * np.pi * 4, 0.24 + 2j * np.pi * 9.35])
    rng = np.random.default_rng(89)
    amplitudes = rng.normal(size=(2, 24)) + 1j * rng.normal(size=(2, 24))
    values = (np.exp(np.outer(tau, poles)) @ amplitudes).real
    values += rng.normal(size=24) + tau[:, None] * rng.normal(size=24)
    q, v, Q = np.split(values, 3, axis=1)
    target = amplitudes[1]
    fit = dict(
        start_s=t[start],
        end_s=t[end],
        samples=end - start + 1,
        center_s=center,
        poles=[dict(frequency_Hz=p.imag / (2 * np.pi), growth_per_s=p.real) for p in poles],
        match=dict(index=1),
    )
    d = dict(t=t, q=q, qv=v, Q=Q)
    assert not np.allclose(q[0], 0.0)
    got = recover(d, fit)
    for name, expected in zip(("q", "velocity", "Q"), np.split(target, 3)):
        np.testing.assert_allclose(
            got[name + "_real"] + 1j * got[name + "_imag"], expected, atol=1e-12
        )
    with pytest.raises(ValueError, match="sample count"):
        recover(d, dict(fit, samples=100))
    with pytest.raises(ValueError, match="no reciprocal"):
        recover(d, dict(fit, match={"index": None}))


def _ideal(wing, s, dt, fac):
    A = fac * np.array([0.1j, 0.02, 0, 0, 1.2 - 0.3j, 0.2, 0, 0])
    D = 2 * (np.exp(s * dt) - 1) / (dt * (np.exp(s * dt) + 1))
    q = wing.K @ A + D**2 * (wing.M @ A)
    signal = dict(**_complex("q", A), **_complex("velocity", D * A), **_complex("Q", q))
    fit = dict(
        match=dict(index=0),
        poles=[
            dict(
                frequency_Hz=s.imag / (2 * np.pi),
                growth_per_s=s.real,
                work_rate_per_s=D.real,
                force_mismatch_Kinv=0,
                velocity_mismatch_M=0,
                **_complex("q", A),
            )
        ],
    )
    return signal, fit


def test_replay_keeps_same_native_phase_and_matches_lattice_clock():
    wing = _wing(3, 6, 4)
    speed = 24.96312
    dt = wing.grid.dx / speed
    s = 2 + 2j * np.pi * 9.5
    a = _mode(*_ideal(wing, s, dt, 1e-5), wing, dt)
    b = _mode(*_ideal(wing, s, dt, -1.7e-4j), wing, dt)
    q = _shape(a)
    np.testing.assert_allclose(q, _shape(b), atol=1e-18)
    assert wing.tip_p @ q == pytest.approx(TIP)
    for periodic in [True, False]:
        result = replay(wing, speed, dt, a, periodic=periodic)
        pole = 1j * s.imag if periodic else s
        Q = result["Q_real"] + 1j * result["Q_imag"]
        np.testing.assert_allclose(Q, wing.aero(speed, pole) @ q, rtol=1e-11, atol=1e-17)
        if periodic:
            velocity = 2 * np.tan(0.5 * dt * s.imag) / dt
            assert result["total_W"] == pytest.approx(
                0.5 * velocity * np.vdot(q, Q).imag, abs=1e-19
            )
    signal, fit = _ideal(wing, s, dt, 1e-5)
    signal["Q_real"] *= -1
    with pytest.raises(ValueError, match="fitted power"):
        _mode(signal, fit, wing, dt)


def test_stored_replay_recomputes_signs_and_rejects_inconsistent_data(tmp_path, monkeypatch):
    wing = _wing(3, 6, 4)
    monkeypatch.setattr("tools.beam_mode_work.LATTICES", ((3, 6, 4), (4, 8, 4)))
    signals, inputs, stations = {}, {}, {}
    for k, dt, sigma in [("U16", 1e-4, -0.1), ("U24", 6e-5, 1.6)]:
        sig, stations[k] = _ideal(wing, sigma + 2j * np.pi * 9, dt, 1e-5)
        signals[k] = {"0": {key: v.tolist() for key, v in sig.items()}}
        inputs[k] = dict(dt_s=dt, speed_m_s=24.96312)
    links = {"U16->U24": dict(consistent=True)}
    grid = tmp_path / "grids.json"
    save_json(
        grid,
        dict(
            kind="sharp-beam-grid-tracking",
            anchor="U16",
            inputs=inputs,
            pairs=links,
            dry_M=wing.M,
            K=wing.K,
            sweeps=[dict(nominal=True, stations=stations, pairs=links)],
        ),
    )
    source = tmp_path / "modes.json"
    old = dict(
        kind="sharp-mode-work",
        tracking_sha256=sha256(grid),
        amplitudes=signals,
        amplitudes_sha256=_digest(signals),
    )
    save_json(source, old)
    report = audit(source, grid, stored=True)
    assert report["grids"]["U16"]["nominal"]["fitted"]["total_W"] < 0
    assert report["grids"]["U24"]["nominal"]["fitted"]["total_W"] > 0
    assert len(report["grids"]["U16"]["panels"]) == 1
    old = json.loads(source.read_text())
    old["amplitudes"]["U24"]["0"]["Q_real"][0] += 0.1
    save_json(source, old)
    with pytest.raises(ValueError, match="altered amplitudes"):
        audit(source, grid, stored=True)


def test_archived_grid_and_clock_controls_share_release_and_recover_power():
    """Check the archived cross-study links without a flow or vortex calculation."""
    folder = Path(__file__).parents[1] / "docs/studies"
    studies = []
    for label, suffix in [("grids", ""), ("clocks", "-clocks")]:
        path = folder / f"beam-tracking-{label}.json"
        track = json.loads(path.read_text())
        work = json.loads((folder / f"beam-mode-work{suffix}.json").read_text())
        assert work["tracking_sha256"] == sha256(path)
        assert work["amplitudes_sha256"] == _digest(work["amplitudes"])
        assert track["speed_report_sha256"] == sha256(folder / "beam-tracking.json")
        m, k = np.asarray(track["dry_M"]), np.asarray(track["K"])
        (fit,) = [s for s in track["sweeps"] if s["nominal"]]
        for name, values in work["grids"].items():
            station = fit["stations"][name]
            pole = station["poles"][station["match"]["index"]]
            row = values["nominal"]
            a = _shape(row)
            v = np.array(row["velocity_real"]) + 1j * np.array(row["velocity_imag"])
            f = np.array(row["Q_real"]) + 1j * np.array(row["Q_imag"])
            assert a[4] - a[5] + a[6] - a[7] == pytest.approx(TIP)
            measured = power(a, v, f, m, k)
            assert measured["rate_per_s"] == pytest.approx(pole["work_rate_per_s"], abs=1e-10)
            for field in ("bending_W", "torsion_W", "total_W"):
                assert measured[field] == pytest.approx(row["fitted"][field], abs=1e-19)
            dt = track["inputs"][name]["dt_s"]
            z = np.exp((pole["growth_per_s"] + 2j * np.pi * pole["frequency_Hz"]) * dt)
            assert row["required"]["rate_per_s"] == pytest.approx(
                (2 * (z - 1) / ((z + 1) * dt)).real, abs=1e-10
            )
        studies.append(track)
    grid, clock = studies
    for name in ("U16", "U24"):
        assert grid["inputs"][name]["sha256"] == clock["inputs"][name]["sha256"]
    assert clock["pairs"]["U16->U16-24"]["same_grid"]
    assert clock["pairs"]["U16-24->U24"]["same_clock"]


def test_derivative_conversion_alone_on_frozen_amplitudes():
    """Hold each measured shape, load and exponent fixed across both physical steps."""
    folder = Path(__file__).parents[1] / "docs/studies"
    track = json.loads((folder / "beam-tracking-clocks.json").read_text())
    work = json.loads((folder / "beam-mode-work-clocks.json").read_text())
    dt = np.array([track["inputs"][key]["dt_s"] for key in ("U16", "U24")])
    assert dt[0] / dt[1] == pytest.approx(1.5)
    shifts = []
    for i, sweep in enumerate(track["sweeps"]):
        for key in ("U16", "U16-24", "U24"):
            fit = sweep["stations"][key]
            p = fit["poles"][fit["match"]["index"]]
            s = p["growth_per_s"] + 2j * np.pi * p["frequency_Hz"]
            delta = np.diff(2 * np.tanh(s * dt / 2) / dt)[0]
            signal = work["amplitudes"][key][str(i)]
            q = _shape(signal)
            force = np.array(signal["Q_real"]) + 1j * np.array(signal["Q_imag"])
            scale = TIP / (q[4] - q[5] + q[6] - q[7])
            delta_power = np.vdot(delta * scale * q, scale * force).real / 2
            shifts.append((abs(delta.real), abs(delta_power)))
    assert len(shifts) == 54
    rate, power_W = np.max(shifts, axis=0)
    assert rate < 2.3e-6
    assert power_W < 2.6e-15
