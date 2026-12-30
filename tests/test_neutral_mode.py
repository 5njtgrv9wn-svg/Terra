"""Dry dispersion and prescribed-motion checks independent of ASTRA."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.beam_wing import BeamDynamics, beam_case
from tools import neutral_mode as neutral
from tools.beam_replay import prescribed


@pytest.fixture(scope="module")
def path():
    answer = neutral.reference()
    assert set(answer) == {"speed_m_s", "frequency_Hz", "q_real", "q_imag", "Q_real", "Q_imag"}
    assert json.loads(json.dumps(answer, allow_nan=False)) == answer
    q = np.array(answer["q_real"]) + 1j * np.array(answer["q_imag"])
    Q = np.array(answer["Q_real"]) + 1j * np.array(answer["Q_imag"])
    assert q.shape == Q.shape == (8,)
    return answer["speed_m_s"], 2 * np.pi * answer["frequency_Hz"], q, Q


def test_reference_matches_actual_astra_beam_coordinates(path):
    u, omega, q, Q = path
    cfg = json.loads(neutral.CASE.read_text())
    cfg.pop("kind")
    c, beam, count, damping = beam_case(cfg)
    model = BeamDynamics(c, c.structural_geometry, beam, count, damping)
    wing = beam.wing(m=12, n=24, wake_chords=20, count=count, rho=c.rho_kg_m3, mirror=False)
    assert u == pytest.approx(26.9922145284, rel=1e-9)
    assert omega / (2 * np.pi) == pytest.approx(7.1205388289, rel=1e-9)
    assert_allclose(model.theta[-1] @ q, 1 + 0j, rtol=0, atol=2e-15)
    assert_allclose(model.axis_z(q)[-1], -wing.tip_h @ q, rtol=1e-13)
    assert_allclose(wing.tip_h @ q, 0.110452884925 + 0.092068412479j, rtol=1e-9)
    assert_allclose(wing.aero(u, 1j * omega) @ q, Q, rtol=1e-11, atol=1e-11)
    dt = wing.grid.dx / u
    d = 2 * np.tan(omega * dt / 2) / dt
    assert_allclose((model.K - d**2 * model.dry_M) @ q, Q, rtol=1e-9, atol=1e-9)
    assert np.linalg.norm((model.K - d**2 * model.M) @ q - Q) > 1e-3
    assert np.linalg.norm((model.K - omega**2 * model.dry_M) @ q - Q) > 1e-3
    # An acceleration-proportional, symmetric displaced-fluid inertia
    # changes the phasor, yet does zero net work over an exact closed path.
    correction = -(d**2) * model.M_displaced @ q
    assert abs(neutral.work(q, correction, omega, 1.0)["cycle_J"]) < 1e-12


def test_power_sign_and_phase_origin():
    omega = 5.0
    q = np.array([1 + 0j, 0])
    Q = 1j * q  # q = cos(omega*t), Q = -sin(omega*t)
    result = neutral.work(q, Q, omega, 0.2)
    assert result["cycle_J"] == pytest.approx(np.pi * 0.2**2)
    assert result["mean_power_W"] == pytest.approx(0.5 * omega * 0.2**2)
    assert result["min_power_W"] == pytest.approx(0)
    assert result["max_power_W"] == pytest.approx(omega * 0.2**2)
    assert neutral.work(q, Q.conj(), omega, 0.2)["cycle_J"] == pytest.approx(-result["cycle_J"])
    assert neutral.work(1j * q, 1j * Q, omega, 0.4)["cycle_J"] == pytest.approx(
        4 * result["cycle_J"]
    )
    assert neutral.work(q, q, omega, 0.2)["cycle_J"] == 0
    with pytest.raises(ValueError):
        neutral.work(q, Q[:1], omega, 0.2)


def test_real_time_prescription_and_panel_loads(path):
    u, omega, q, _ = path
    wing = neutral._wing(6, 12, 8)
    dt = wing.grid.dx / u
    d = 2 * np.tan(omega * dt / 2) / dt
    z = np.exp(1j * omega * dt * np.arange(1200)[:, None])
    discrete, analytic_v, analytic = neutral._pressure(wing, u, omega, q)
    # Advance an independent wake from steady negative time, allowing
    # the startup transient to decay before checking both velocity laws.
    for frequency, load in ((d, discrete), (omega, analytic_v)):
        force, _ = prescribed(wing, u, (z * q).real, (1j * frequency * z * q).real)
        assert_allclose(force[-200:], (z[-200:] * load).real, rtol=1e-10, atol=1e-10)
    assert np.linalg.norm(discrete - analytic_v) > 1e-6
    assert np.linalg.norm(analytic - analytic_v) > 1e-6


def test_work_integrals_and_grid_change_hold_the_path_fixed(path):
    u, omega, q, Q = path
    wing = neutral._wing(*neutral.PANELS)
    pole, _, _ = neutral._mode(wing)
    peak = np.deg2rad(0.05)
    checks = neutral._verify(wing, pole, q, Q, peak)
    assert max(checks["relative_defects"].values()) < 1e-10
    first = checks["samples"][0]
    assert first["power_W"] == pytest.approx(460.160888e-6, rel=1e-8)
    assert first["tip_down_m"] > 0 and checks["samples"][2]["tip_down_m"] < 0
    W = checks["continuous_work"]
    assert W["bending_J"] == pytest.approx(14.457071914e-6, rel=1e-8)
    assert W["torsion_J"] == pytest.approx(-W["bending_J"], abs=1e-15)
    assert abs(W["cycle_J"]) < 1e-15
    # Direct midpoints integrate instantaneous physical power over an
    # eighth-cycle, independent of the closed-form work primitive.
    phi = (np.arange(2048) + 0.5) * np.pi / (4 * 2048)
    z = peak * np.exp(1j * phi[:, None])
    mean = np.mean(np.sum((z * Q).real * (z * 1j * omega * q).real, axis=1))
    assert checks["samples"][1]["work_from_zero_J"] == pytest.approx(
        mean * np.pi / (4 * omega), rel=1e-7
    )
    coarse, medium, fine = [neutral._sample(m, 2 * m, 20, u, omega, q, peak) for m in (6, 12, 18)]
    assert coarse["discrete"]["cycle_J"] == pytest.approx(-2.9583203e-6, rel=1e-6)
    assert abs(medium["discrete"]["cycle_J"]) < 1e-15
    assert fine["discrete"]["cycle_J"] == pytest.approx(0.9794850e-6, rel=1e-6)
    assert medium["analytic_derivatives"]["cycle_J"] == pytest.approx(2.21710555e-8, rel=1e-6)


def test_json_cli_and_overwrite_guard(capsys, tmp_path):
    neutral.main([])
    result = json.loads(capsys.readouterr().out)
    assert len(result["q_real"]) == 8
    existing = tmp_path / "mode.json"
    existing.write_text("keep")
    with pytest.raises(SystemExit):
        neutral.main(["--out", str(existing)])
    assert existing.read_text() == "keep"


def test_refinement_trend_uses_only_the_fixed_aspect_sequence():
    rows = [dict(m=m, n=2 * m, discrete=dict(cycle_J=3e-6 - 0.2e-6 / m)) for m in (6, 12, 18, 24)]
    rows.append(dict(m=12, n=48, discrete=dict(cycle_J=-1)))
    trend = neutral._trend(rows)
    assert trend["apparent_order_6_12_24"] == pytest.approx(1)
    assert_allclose(list(trend["linear_in_inverse_m_intercepts_J"].values()), 3e-6)
    rows[0]["discrete"]["cycle_J"] = 1
    assert neutral._trend(rows)["apparent_order_6_12_24"] is None
