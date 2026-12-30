"""Analytic checks of the independent pitch history and raster audits."""

import json

import numpy as np
import pytest

from tools.pitch_audit import _trace, audit, cycle, harmonics, transition_sensitivity


def test_phase_and_work_invariant_under_origin_and_axis():
    # Relative phase +120°, mean product (2*3/2)*cos(120°).
    for origin in (-2.0, 0.0, 1.23):
        for sign in (1.0, -1.0):
            p = origin + 2 * np.pi / 3
            r = 2 * sign * np.array([np.cos(origin), np.sin(origin)])
            m = 3 * sign * np.array([np.cos(p), np.sin(p)])
            result = harmonics(m, r)
            assert result["phase_gap_deg"] == pytest.approx(120)
            assert result["power"] == pytest.approx(-1.5)
    assert harmonics([0.0, 0.0], [1.0, 0.0])["phase_gap_deg"] is None


@pytest.mark.parametrize("coefficient", [-0.07, 0.0, 0.05])
def test_native_noninteger_period_quadrature(coefficient):
    # Include a strong mean, large quadrature signal, third harmonic and a
    # displaced-fluid inertia term. Only the in-phase term contributes to work.
    t = np.arange(0, 3, 0.00123)
    start, period, amplitude = 0.337, 2.08, 0.08
    omega = 2 * np.pi / period
    psi = omega * (t - start)
    cm = 1 + coefficient * np.cos(psi) - 0.2 * np.sin(psi) + 0.15 * np.cos(3 * psi)
    raw = cm + 0.03 * np.sin(psi)
    loads = [cm, raw, cm * 2, raw / 2, -0.001 * np.cos(psi)]
    result = cycle(t, loads, start, period, amplitude)
    expected = coefficient * omega * amplitude / 2
    for key in ("power", "loop_power", "raw_power", "raw_loop_power"):
        assert result[key] == pytest.approx(expected, abs=3e-8)
    assert result["mean_CL"] == pytest.approx(2)
    assert result["mean_CD"] == pytest.approx(0.5)
    assert result["trimmed_midpoint_delta_power"] == pytest.approx(
        -0.0005 * omega * amplitude, rel=2e-6
    )
    with pytest.raises(ValueError, match="incomplete"):
        cycle(t, loads, start + period, period, amplitude)


def test_raster_fit_with_gaps_no_leakage_from_mean_and_harmonics():
    # Synthetic, partially occluded waveform with the same vertical calibration.
    mask = np.zeros((302, 445), dtype=bool)
    x = np.arange(97, 435)
    x = x[x % 10 < 7]
    t = 2 * np.pi * (x - 97) / 338
    val = -0.1 + 0.04 * np.cos(t) + 0.02 * np.sin(t) + 0.03 * np.cos(2 * t)
    y = np.rint(42.5 + (0.06 - val) * (301 - 42.5) / 0.3).astype(int)
    mask[y, x] = True
    np.testing.assert_allclose(_trace(mask, 97, 435, 12, 0.06, 0.3, 4), [0.04, 0.02], atol=0.0001)
    with pytest.raises(ValueError, match="few trace"):
        _trace(~np.ones_like(mask), 97, 435, 12, 0.06, 0.3, 4)


def test_saved_force_current_arm_and_si_time(tmp_path):
    c = {
        "pitch": {"mode": "forced", "reduced_speed": 2, "hold_chords": 0.0},
        "steps": 3200,
        "chord_m": 0.2,
        "span_m": 0.4,
        "alpha_deg": 0.0,
        "speed_m_s": 4.0,
        "rho_kg_m3": 2.0,
        "lattice_speed": 0.05,
        "cells_per_chord": 20,
        "wall": "diffuse",
    }
    (tmp_path / "case.json").write_text(json.dumps(c))
    (tmp_path / "status.json").write_text(json.dumps(dict(status="complete", samples=3200)))
    t_c = 0.05
    m0 = 16 * 0.2**2 * 0.4
    dt = t_c * 0.05 / 20
    meta = {"astra": {"dx": 0.01, "dt": dt, "rho": 2.0}, "displaced_inertia_kg_m2": 1e-4}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    t = np.arange(1, 3201) * dt
    psi = np.pi * t / t_c
    angle = np.deg2rad(5) * np.sin(psi)
    rate = np.deg2rad(5) * np.pi * np.cos(psi)
    acc = -((np.pi / t_c) ** 2) * angle
    cm = -0.07 + 0.024 * np.cos(psi) + 0.04 * np.sin(psi)
    torque = cm * m0 - 1e-4 * acc
    fz = torque / (0.1 * np.cos(angle))
    data = {
        "step": np.arange(1, 3201),
        "time_s": t,
        "time_chords": t / t_c,
        "pitch_deg": np.rad2deg(angle),
        "omega_rad_s": rate / t_c,
        "angular_acceleration_rad_s2": acc,
        "CM": torque / m0,
        "torque_Nm": torque,
        "CM_exterior_estimate": cm,
        "power": cm * rate,
        "CL": fz / 1.28,
        "CD": np.zeros_like(t),
    }
    np.savetxt(
        tmp_path / "history.csv",
        np.column_stack(list(data.values())),
        delimiter=",",
        header=",".join(data),
        comments="",
    )
    sample = np.arange(10, len(t), 53)
    arm = np.array([[-0.1, 0, 0], [0.1, 0, 0]])
    displacement = np.zeros((len(sample), 2, 3))
    displacement[:, :, 0] = np.outer(np.cos(angle[sample]) - 1, arm[:, 0])
    displacement[:, :, 2] = np.outer(-np.sin(angle[sample]), arm[:, 0])
    force = np.zeros_like(displacement)
    force[:, 0, 2] = fz[sample]
    np.savez(
        tmp_path / "fields.npz",
        step=sample + 1,
        points=arm + [0.1, 0, 0],
        u=displacement,
        force=force,
        pressure=np.ones((len(sample), 5, 3)) * 8,
    )
    result = audit(tmp_path)
    assert result["late"]["power"] == pytest.approx(0.012 * np.pi * np.deg2rad(5), rel=1e-5)
    assert result["snapshots"]["max_torque_error_Nm"] < 1e-16
    assert result["snapshots"]["late_slice_mean_Cp_inlet"] == pytest.approx(0.5)
    assert result["snapshots"]["late_slice_peak_abs_drho_over_rho"] == pytest.approx(12 / 80**2)
    assert result["checks"]["max_late_power_error"] < 1e-15
    assert result["checks"]["max_exterior_CM_error"] < 1e-15
    with pytest.raises(ValueError, match="post-ramp"):
        audit(tmp_path, count=4)
    (tmp_path / "status.json").write_text(json.dumps(dict(status="failed", samples=3200)))
    with pytest.raises(ValueError, match="incomplete"):
        audit(tmp_path)


def test_transition_diagnostic_leaves_integrand_unchanged():
    t = np.arange(6)
    moment = np.array([1.0, 2.0, 9.0, 10.0, 5.0, 6.0])
    event = moment > 7.0
    late = t >= 2
    rate = np.array([1.0, -2.0, 0.0, 1.0])
    result = transition_sensitivity(t, moment, event, late, rate)
    assert result["late_transition_steps"] == 2
    assert result["max_late_abs_delta_CM_at_transition"] == 7
    assert result["native_sample_power"] == pytest.approx((9 - 20 + 6) / 4)
    key = "native_sample_power_interpolating_transitions_only"
    assert result[key] == pytest.approx((3 - 8 + 6) / 4)
    np.testing.assert_array_equal(moment, [1, 2, 9, 10, 5, 6])
    event[-1] = True
    assert transition_sensitivity(t, moment, event, late, rate)[key] is None
