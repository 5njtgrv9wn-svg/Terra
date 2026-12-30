"""Independent work, spectrum and frequency checks. No fluid solve."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.beam_wing import beam_case
from terra.output import save_json
from tools.beam_frequency import (
    audit,
    dry_projection,
    fit_motion,
    main,
    phase_work,
    signed_spectrum,
    vortex_force,
)
from tools.beam_replay import prescribed, replay

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return json.loads((ROOT / "cases/beam-wing.json").read_text())


@pytest.mark.parametrize("n", [200, 201])
def test_signed_bands_and_dual_norm(n):
    x = np.arange(n) * 2 * np.pi / n
    F = np.column_stack((np.sin(5 * x), np.cos(30 * x)))
    dq = F * np.array([2.0, -1.0]) / n
    stiff = np.diag([1.0, 4.0])

    # Exactly +1 J in flexure and -0.5 J in torsion.
    def result(f, dx, K, **kwargs):
        return signed_spectrum(f, dx, 1 / n, K, [5.0, 30.0, n / 2], **kwargs)

    r = result(F, dq, stiff)
    assert r["total_J"] == pytest.approx(0.5)
    assert [p["bin_Hz"] for p in r["force_peaks"][:2]] == pytest.approx([5, 30])
    first, second = r["above"]
    assert first["total_J"] == pytest.approx(-0.5)
    assert first["fraction_of_net"] == pytest.approx(-1.0)
    assert first["force_rms_fraction"] == pytest.approx(1 / np.sqrt(5))
    assert abs(second["total_J"]) < 1e-20
    # Change of modal units cancels in signed work and force norm.
    scale = np.array([3.0, 0.02])
    scaled = result(F * scale, dq / scale, stiff * scale**2)
    assert scaled["above"][0]["force_rms_fraction"] == pytest.approx(first["force_rms_fraction"])
    assert scaled["total_J"] == pytest.approx(0.5)
    windowed = result(F, dq, stiff, hann=True)
    expected = np.sum(np.hanning(n) ** 2 * np.sum(F * dq, axis=1))
    assert windowed["total_J"] == pytest.approx(expected)
    assert abs(windowed["parseval_error_J"]) < 1e-14
    if not n % 2:
        z = (-1.0) ** np.arange(n)
        nyquist = np.column_stack((z, z))
        assert result(nyquist, nyquist / n, stiff)["total_J"] == pytest.approx(2.0)


@pytest.mark.parametrize("growth", [-2.0, 0.0, 3.0])
def test_phase_boundary_and_sign(growth):
    A = np.array([0.8 + 0.4j, -0.12j])
    F = np.array([-0.1 + 0.3j, -1.1 - 0.01j])
    s = growth + 2j * np.pi * 7.0
    tau = np.linspace(-0.22, 0.22, 3000)

    def direct(rotation):
        wave = np.exp(s * tau[:, None] + 1j * rotation)
        q, f = (wave * A).real, (wave * F).real
        return np.sum(np.diff(q, axis=0) * 0.5 * (f[1:] + f[:-1]))

    r = phase_work(tau, s, A, F, 2.0)
    assert r["window_J"] == pytest.approx(direct(0), abs=1e-13)
    assert r["phase_mean_J"] == pytest.approx(0.5 * (direct(0) + direct(np.pi / 2)))
    assert r["boundary_J"] == pytest.approx(0.5 * (direct(0) - direct(np.pi / 2)))
    if growth == 0:
        # Damping removes energy. At an exact cycle, discrete trapezoid
        # differs from the continuous integral by the sinc factor.
        period = np.linspace(0, 1 / 7, 101)
        d = phase_work(period, s, A, -s * A, 1.0)
        assert d["cycle_J"] == pytest.approx(-np.pi * s.imag * np.vdot(A, A).real)
        assert d["window_J"] == pytest.approx(np.sinc(2 / 100) * d["cycle_J"])
        assert abs(d["boundary_J"]) < 1e-14
    else:
        assert r["cycle_J"] is None


def test_exact_exponential_for_two_clocks(cfg):
    c, b, k, _ = beam_case({k: v for k, v in cfg.items() if k != "kind"})
    w = b.wing(m=4, n=8, wake_chords=8, count=k, rho=c.rho_kg_m3)
    speed = c.speed_m_s
    dt = w.grid.dx / speed
    A = np.zeros(2 * k, complex)
    A[0], A[k] = 0.03 + 0.01j, 0.002 - 0.013j
    s = 3.1 + 2j * np.pi * 10.4
    same = vortex_force(w, speed, dt, s, A)
    np.testing.assert_allclose(same, w.aero(speed, s) @ A, atol=3e-14)
    two = vortex_force(w, speed, c.dt, s, A)
    assert np.linalg.norm(two - same) > 1e-5
    # Compare independently to the prescribed time-domain wake after startup.
    z = np.exp(s * dt * np.arange(-800, 1))[:, None]
    v = A * (2 / c.dt) * (np.exp(s * c.dt) - 1) / (np.exp(s * c.dt) + 1)
    time, _ = prescribed(w, speed, (z * A).real, (z * v).real)
    np.testing.assert_allclose(time[-40:], (z[-40:] * two).real, atol=1e-11)


def _trajectory(folder, cfg, impulse):
    """One pole plus a static offset with exact mean-load work balance."""
    cfg.update(steps=17500, modal_damping=0.004)
    if impulse:
        cfg.update(wall="sharp", displaced_mass=False, outer_time_scheme="impulse")
    c, b, k, damping = beam_case({k: v for k, v in cfg.items() if k != "kind"})
    d = b.strips(k, c.rho_kg_m3, damping)
    md = d.dry_M * (0.025 if c.displaced_mass else 0.0)
    t = c.dt * np.arange(c.steps + 1)
    s = 2.0 + 2j * np.pi * 9.5
    D = 2 * np.tanh(0.5 * s * c.dt) / c.dt
    A = np.zeros(2 * k, complex)
    A[0], A[k] = 0.004 + 0.003j, -0.008 - 0.001j
    z = np.exp(s * (t[:, None] - 0.4))
    q, v, a = (z * A).real + 0.5 * A.real, (z * A * D).real, (z * A * D**2).real
    Q = q @ d.K.T + v @ d.C.T + a @ (d.dry_M - md).T
    if impulse:
        Q[1:] = 0.5 * (Q[1:] + Q[:-1])
        Q[0] = 0
    save_json(folder / "case.json", cfg)
    save_json(folder / "status.json", dict(status="complete", samples=c.steps))
    save_json(
        folder / "metadata.json",
        dict(
            mechanics="beam",
            restart_step=0,
            beam_shapes=k,
            lattice_dt_s=c.dt,
            outer_time_scheme=c.outer_time_scheme,
        ),
    )
    np.savez(
        folder / "coordinates.npz",
        t=t,
        q=q,
        qv=v,
        qa=a,
        Q=Q,
        dry_M=d.dry_M,
        M_displaced=md,
        K=d.K,
        C=d.C,
    )
    return s, A


@pytest.mark.parametrize("impulse", [False, True])
def test_native_clock_growth_and_closure(tmp_path, cfg, impulse):
    s, A = _trajectory(tmp_path, cfg, impulse)
    r = audit(tmp_path, start_s=0.2)
    fit = r["fit"]
    assert fit["frequency_Hz"] == pytest.approx(9.5, abs=1e-8)
    assert fit["growth_per_s"] == pytest.approx(2.0, abs=1e-8)
    assert fit["converged"] and not fit["at_bound"]
    assert fit["descriptive"]
    np.testing.assert_allclose(
        fit["q_real"] + 1j * fit["q_imag"], A * np.exp(s * (fit["center_s"] - 0.4)), atol=1e-11
    )
    assert fit["residual_K"] < 1e-9
    assert fit["velocity_residual_M"] < 1e-9
    assert fit["velocity_amplitude_mismatch_M"] < 1e-9
    # First cantilever flexure shape has h=2 at the tip, first torsion has p=1.
    ratio = A[len(A) // 2] / A[0]
    assert fit["tip_pitch_minus_down_deg"] == pytest.approx(np.angle(ratio, deg=True))
    assert fit["tip_chord_pitch_over_plunge"] == pytest.approx(abs(ratio))
    assert 0 < fit["bending_elastic_fraction"] < 1
    assert fit["force_residual_dual"] < 1e-9
    assert fit["exterior_fit"]["mismatch_vs_required"] < 1e-9
    for c in r["channels"].values():
        assert c["extrema"]["median_Hz"] == pytest.approx(9.5, abs=0.02)
        assert c["envelope"]["frequency_Hz"] == pytest.approx(9.5, abs=0.0001)
    ext = r["native"]["exterior_estimate"]
    assert ext["relative_balance_error"] < 1e-10
    projected = r["dry_projection"]
    assert sum(projected["exterior_work_J"]) == pytest.approx(ext["total_J"])
    assert sum(projected["mean_energy_fraction"]) == pytest.approx(1.0)
    assert max(abs(projected["balance_gap_J"])) < 1e-13
    assert projected["first_two_fit"]["frequency_Hz"] == pytest.approx(9.5)
    assert r["work_spectrum"]["rectangular"]["total_J"] == pytest.approx(ext["total_J"])
    assert r["pencil"]["fits"]


def test_insufficient_cycles_and_drift():
    t = np.linspace(0, 1, 500)
    q = np.column_stack((t, 1.0 + 0.1 * t))
    assert fit_motion(t, q, np.eye(2)) is None
    assert fit_motion(t, np.sin(2 * np.pi * q), np.eye(2)) is None


def test_zero_release(tmp_path, cfg):
    _trajectory(tmp_path, cfg, False)
    archive = tmp_path / "coordinates.npz"
    with np.load(archive) as d:
        rec = dict(d)
    for key in ("q", "qv", "qa", "Q"):
        rec[key].fill(0.0)
    np.savez(archive, **rec)
    result = audit(tmp_path, start_s=0.25)
    assert result["fit"] is None and result["pencil"] is None
    assert result["dry_projection"]["mean_energy_fraction"] is None
    assert result["channels"]["pitch_rad"]["extrema"]["median_Hz"] is None
    assert result["work_spectrum"]["rectangular"]["above"][0]["fraction_of_net"] is None
    save_json(tmp_path / "result.json", result)


def test_fast_disturbance_spatial_check():
    # A high dry mode carries more strain energy despite its small displacement.
    # The independently restricted fit should still recover the slow response.
    from types import SimpleNamespace

    w = 2 * np.pi * np.array([3.0, 11.0, 53.0])
    dry = SimpleNamespace(K=np.diag(w**2), M=np.eye(3), C=np.zeros((3, 3)))
    t = np.linspace(0, 1, 2001)
    rate = 2 * np.pi * np.array([9.0, 9.0, 53.0])
    q = np.cos(t[:, None] * rate) * [1.0, 0.4, 0.12]
    v = -np.sin(t[:, None] * rate) * rate * [1.0, 0.4, 0.12]
    force = 0.5 * (q[:-1] + q[1:]) * (w**2 - rate**2)
    out = dry_projection(dry, t, q, v, force)
    assert out["first_two_fit"]["frequency_Hz"] == pytest.approx(9.0)
    mixed = fit_motion(t, q, dry.K)[2]
    assert mixed["frequency_Hz"] == pytest.approx(53.0, abs=0.01)
    assert not mixed["descriptive"]
    np.testing.assert_allclose(out["motion_peak_bin_Hz"], [9.0, 9.0, 53.0], atol=0.03)


def test_paired_replay_and_cli(tmp_path, cfg, monkeypatch):
    _trajectory(tmp_path, cfg, False)
    summary, fields = replay(tmp_path, m=6, n=10, wake_chords=6)
    record, arrays, output = [tmp_path / name for name in ("r.json", "r.npz", "f.json")]
    save_json(record, summary)
    np.savez(arrays, **fields)
    monkeypatch.setattr(
        "sys.argv",
        [
            "beam_frequency",
            str(tmp_path),
            "--out",
            str(output),
            "--replay",
            str(record),
            "--fields",
            str(arrays),
        ],
    )
    main()
    data = json.loads(output.read_text())
    assert data["grid"] == summary["grid"]
    assert data["common"]["difference"]["rectangular"]["total_J"] == pytest.approx(
        summary["common"]["uvlm_vs_exterior"]["work_difference_J"]
    )
    with pytest.raises(FileExistsError):
        main()
    with pytest.raises(ValueError, match="require a replay"):
        audit(tmp_path, fields=arrays)
    with pytest.raises(ValueError, match="post-forcing"):
        audit(tmp_path, start_s=0)
    np.savez(arrays, **dict(fields, Q_uvlm=-fields["Q_uvlm"]))
    with pytest.raises(ValueError, match="work mismatch"):
        audit(tmp_path, replay=record, fields=arrays)
    save_json(record, dict(summary, grid=dict(summary["grid"], m=7)))
    with pytest.raises(ValueError, match="clocks disagree"):
        audit(tmp_path, replay=record)
    summary["input_sha256"]["coordinates.npz"] = "different"
    save_json(record, summary)
    with pytest.raises(ValueError, match="different run"):
        audit(tmp_path, replay=record)
