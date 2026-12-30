"""Prescribed-motion UVLM checks using analytic histories. No CFD required."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg

from terra.beam_wing import beam_case
from terra.output import save_json
from tools.beam_replay import _resample, main, native, prescribed, replay

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return json.loads((ROOT / "cases/beam-wing.json").read_text())


def system(config):
    return beam_case({k: v for k, v in config.items() if k != "kind"})


def test_constant_and_harmonic_prescribed_motion(config):
    c, beam, count, _ = system(config)
    wing = beam.wing(m=4, n=10, wake_chords=8, count=count, rho=c.rho_kg_m3)
    U = c.speed_m_s
    dt = wing.grid.dx / U
    A = np.zeros(wing.r, dtype=complex)
    A[0], A[count] = 0.0005, 0.0008 - 0.0002j
    steady = np.broadcast_to(A.real, (30, wing.r))
    f, _ = prescribed(wing, U, steady, np.zeros_like(steady))
    expected = wing.aero(U, 0) @ A.real
    np.testing.assert_allclose(f, np.broadcast_to(expected, f.shape), atol=1e-12)
    # Use the Newmark velocity symbol for an exact comparison with the
    # harmonic elimination, including BDF2 pressure and the shed wake.
    samples = 48
    t = np.arange(40 * samples + 1) * dt
    s = 2j * np.pi / (samples * dt)
    z = np.exp(s * t[:, None])
    q, v = (z * A).real, (z * A * (2 * np.tanh(s * dt / 2) / dt)).real
    F, shed = prescribed(wing, U, q, v)
    Q = wing.aero(U, s) @ A
    np.testing.assert_allclose(F[-samples:], (z[-samples:] * Q).real, atol=2e-12)
    data = dict(q=q, rate=v, time_s=t, shed_m2_s=shed)
    idx = np.array([0, 1, 2, 7, 90, len(t) - 1])
    np.testing.assert_allclose(wing.panels(data, idx, U, 0)[2], F[idx], atol=2e-12)
    sl = slice(-samples - 1, None)
    work = np.sum(0.5 * (F[sl][1:] + F[sl][:-1]) * np.diff(q[sl], axis=0))
    exact = 0.5 * samples * np.sin(s.imag * dt) * np.imag(A.conj() @ Q)
    assert work == pytest.approx(exact, rel=1e-10)
    with pytest.raises(ValueError):
        prescribed(wing, U, q, v[1:])


def test_dry_free_motion_recovers_exterior_zero(config):
    c, beam, count, _ = system(config)
    d = beam.strips(count)
    vals, modes = linalg.eigh(d.K, d.dry_M)
    omega = vals[0] ** 0.5
    theta = 2 * np.arctan(0.5 * omega * c.dt)
    u = theta * np.arange(4001)[:, None]
    q = np.sin(u) * modes[:, 0]
    v = omega * np.cos(u) * modes[:, 0]
    a = -(omega**2) * q
    md = 0.03 * d.dry_M
    raw = -a @ md.T
    result = native(np.arange(len(q)) * c.dt, q, v, a, raw, d.dry_M, md, d.K, d.C, False)
    assert result["raw"]["relative_balance_error"] < 1e-12
    assert result["exterior_estimate"]["relative_balance_error"] < 1e-12
    assert abs(result["raw"]["total_J"]) > 1e-3
    assert abs(result["exterior_estimate"]["total_J"]) < 1e-10


def test_filter_suppresses_false_low_frequency():
    # 94 Hz sampled at 100 Hz would be indistinguishable from a 6 Hz signal.
    dt = 0.0005
    t = dt * np.arange(5001)
    ts = 0.3 + 0.01 * np.arange(190)
    from scipy.signal import firwin

    h = firwin(641, 25, fs=1 / dt, window=("kaiser", 8.6))
    x = np.cos(2 * np.pi * t[:, None] * np.array([6.0, 94.0]))
    y = _resample(x, 0, dt, h, ts)
    np.testing.assert_allclose(y[:, 0], np.cos(2 * np.pi * 6 * ts), atol=1e-4)
    assert abs(y[:, 1]).max() < 1e-5


def harmonic_run(folder, cfg, impulse=False, steps=12000):
    """Construct an exactly work-balanced prescribed harmonic record."""
    cfg = dict(cfg, steps=steps, modal_damping=0.005)
    if impulse:
        cfg.update(wall="sharp", displaced_mass=False, outer_time_scheme="impulse")
    c, beam, count, damping = system(cfg)
    d = beam.strips(count, c.rho_kg_m3, damping)
    md = (0.03 if c.displaced_mass else 0) * d.dry_M
    t = c.dt * np.arange(c.steps + 1)
    s = 2j * np.pi * 7
    D = 2 * np.tanh(s * c.dt / 2) / c.dt
    A = np.zeros(2 * count, dtype=complex)
    A[0], A[count] = 0.0002, 0.0003 * (1 - 0.4j)
    z = np.exp(s * t[:, None])
    q, v, a = (z * A).real, (z * A * D).real, (z * A * D**2).real
    force = (d.K + D * d.C + D**2 * (d.dry_M - md)) @ A
    F = (z * force).real
    if impulse:
        F[1:] = 0.5 * (F[1:] + F[:-1])
        F[0] = 0
        a = linalg.solve(d.dry_M, (F - q @ d.K.T - v @ d.C.T).T).T
    save_json(folder / "case.json", cfg)
    save_json(folder / "status.json", dict(status="complete", samples=c.steps))
    save_json(
        folder / "metadata.json",
        dict(
            restart_step=0,
            mechanics="beam",
            beam_shapes=count,
            lattice_dt_s=c.dt,
            outer_time_scheme=c.outer_time_scheme,
        ),
    )
    arrays = dict(t=t, q=q, qv=v, qa=a, Q=F, dry_M=d.dry_M, K=d.K, C=d.C, M_displaced=md)
    np.savez(folder / "coordinates.npz", **arrays)
    return arrays, force, A, s


@pytest.mark.parametrize("impulse", [False, True])
def test_replay_time_alignment_and_work(tmp_path, config, impulse):
    arrays, F, A, s = harmonic_run(tmp_path, config, impulse)
    report, fields = replay(tmp_path, m=6, n=10, wake_chords=6)
    t = fields["t"]
    z = np.exp(s * t[:, None])
    dt = arrays["t"][1]
    # Interval averages belong at interval midpoints. Their cosine factor
    # remains, with no spurious half-step phase shift.
    gain = np.cos(s.imag * dt / 2) if impulse else 1.0
    np.testing.assert_allclose(fields["q"], (z * A).real, atol=1e-8)
    np.testing.assert_allclose(fields["Q_raw"], gain * (z * F).real, atol=2e-5 * abs(F).max())
    for key in ("raw", "exterior_estimate"):
        assert report["native"][key]["relative_balance_error"] < 1e-11
    assert report["sampled_panel_projection_max_error_Nm"] < 1e-11
    assert report["trim"]["reset_s"] + report["trim"]["wake_time_s"] < t[0]
    assert report["later"]["start_s"] > t[0]
    assert report["common"]["reset_vs_uvlm"]["error_over_reference"] < 0.01
    save_json(tmp_path / "output.json", report)


def test_invalid_records_and_windows(tmp_path, config):
    data, *_ = harmonic_run(tmp_path, config)
    for option in (dict(start_s=0), dict(end_s=1e3), dict(cutoff_hz=1e5), dict(end_s=0.15)):
        with pytest.raises(ValueError):
            replay(tmp_path, **option)
    cfg = json.loads((tmp_path / "case.json").read_text())
    save_json(tmp_path / "case.json", dict(cfg, gust_cycles=0))
    with pytest.raises(ValueError, match="continuous gust"):
        replay(tmp_path)
    save_json(tmp_path / "case.json", cfg)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    save_json(tmp_path / "metadata.json", dict(meta, restart_step=1))
    with pytest.raises(ValueError, match="restart"):
        replay(tmp_path)
    save_json(tmp_path / "metadata.json", meta)
    for key, damaged in (
        ("t", data["t"][::-1]),
        ("q", data["q"][1:]),
        ("dry_M", data["dry_M"] * 1.03),
        ("M_displaced", -data["M_displaced"]),
    ):
        np.savez(tmp_path / "coordinates.npz", **dict(data, **{key: damaged}))
        with pytest.raises(ValueError):
            replay(tmp_path)
    save_json(tmp_path / "status.json", dict(status="failed"))
    with pytest.raises(ValueError, match="completed"):
        replay(tmp_path)


def test_cli_fields(tmp_path, config, monkeypatch):
    harmonic_run(tmp_path, config)
    summary, fields = tmp_path / "replay.json", tmp_path / "replay.npz"
    monkeypatch.setattr(
        "sys.argv",
        [
            "beam_replay",
            str(tmp_path),
            "--out",
            str(summary),
            "--fields",
            str(fields),
            "--m",
            "6",
            "--n",
            "10",
            "--wake-chords",
            "6",
        ],
    )
    main()
    result = json.loads(summary.read_text())
    with np.load(fields) as data:
        assert np.allclose(np.diff(data["t"]), result["common"]["dt_s"])
        for name in ("raw", "exterior_estimate", "uvlm", "reset"):
            force = data["Q_" + name]
            work = np.sum(0.5 * (force[:-1] + force[1:]) * np.diff(data["q"], axis=0))
            assert result["common"][name]["total_J"] == pytest.approx(work, rel=1e-10)
    with pytest.raises(FileExistsError):
        main()
