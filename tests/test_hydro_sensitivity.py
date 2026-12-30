"""Manufactured checks for the sensitivity report. No simulation or ASTRA library."""

import json

import numpy as np
import pytest

from tools.hydro_sensitivity import (
    ARMS,
    DRY,
    NU,
    Q_S,
    E,
    discover,
    dry_matrices,
    history,
    motion,
    spectrum,
    validate,
)
from tools.hydrofoil import configurations


def test_constant_strain_and_consistent_mass():
    p = np.asarray(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=float,
    )
    cell = np.arange(8)[None, :]
    modes = np.zeros((3, 8, 3))
    modes[0, :, 0] = p[:, 0]
    modes[1, :, 0] = p[:, 1]
    modes[2, :, 2] = 1
    mass, volume, stiffness = dry_matrices(p, cell, modes)
    np.testing.assert_allclose(volume, 1)
    np.testing.assert_allclose(mass @ np.ones(8), DRY / 8)
    assert p[:, 0] @ mass @ p[:, 0] == pytest.approx(DRY / 3)
    axial = E * (1 - NU) / ((1 + NU) * (1 - 2 * NU))
    shear = E / (2 * (1 + NU))
    np.testing.assert_allclose(stiffness / E, np.diag([axial / E, shear / E, 0]), atol=1e-13)
    with pytest.raises(ValueError, match="Jacobian"):
        dry_matrices(p[:, ::-1], cell, modes)


def test_peak_spacing_distinct_from_dft():
    dt = 50e-6
    t = np.arange(1, 1001) * dt
    # Positive offset ensures timing does not depend on a zero crossing.
    tip = 40e-6 - 10e-6 * np.cos(2 * np.pi * 53 * t)
    fit = motion(tip, dt)
    assert fit["Hz"] == pytest.approx(53, abs=1e-5)
    assert fit["first_ms"] == pytest.approx(500 / 53)
    assert fit["first_um"] == pytest.approx(50, abs=0.001)
    assert (fit["periods"], fit["bin_Hz"]) == (2, 60)


def test_insufficient_crests_retain_measurable_quantities():
    flat = motion(np.ones(120), 1e-3)
    assert flat["Hz"] is None and flat["first_ms"] is None and flat["bin_Hz"] is None
    single = motion(1e-6 * np.array([0.0, 1.0, 2.0, 1.0, 0.0]), 1e-3)
    assert single["first_ms"] == 3 and single["first_um"] == 2
    assert single["periods"] == 0 and single["Hz"] is None


def test_band_variance_with_nyquist_and_offset():
    t = np.arange(1000) / 1000
    y = 10 + np.sin(2 * np.pi * 60 * t) + 0.5 * np.cos(2 * np.pi * 500 * t)
    spec = spectrum(y, 1e-3)
    assert spec["bin_Hz"] == 60
    assert spec["rms"] == pytest.approx(np.sqrt(0.75))
    assert spec["share50_70"] == pytest.approx(2 / 3)
    assert spectrum(np.ones_like(t), 1e-3)["share50_70"] is None


def test_si_force_and_time(tmp_path):
    p = tmp_path / "history.csv"
    header = "time_s,lift_N,drag_N,CL,CD\n"
    p.write_text(header + "1,2.8,1.4,.5,.25\n")
    assert Q_S == pytest.approx(5.6)
    assert history(p, 1, 1)["CD"][0] == 0.25
    with pytest.raises(ValueError, match="sampling times"):
        history(p, 1, 0.1)
    p.write_text(header + "1,2.8,1.4,.5,.5\n")
    with pytest.raises(ValueError, match="normalization"):
        history(p, 1, 1)


def test_running_cases_skipped(tmp_path, capsys):
    base = tmp_path / "hydro-moving-half-dt"
    single = tmp_path / "hydro-moving-half-dt-one"
    for p, status in [(base, "running"), (single, "complete")]:
        p.mkdir()
        (p / "status.json").write_text(json.dumps({"status": status, "samples": 97}))
    assert discover(tmp_path, "moving", "half-dt") == [single]
    assert "running, 97 release samples" in capsys.readouterr().err
    (single / "status.json").write_text("{")
    assert not discover(tmp_path, "moving", "half-dt")
    assert "incomplete" in capsys.readouterr().err


def test_generated_pairs_and_reject_wrong_specimen():
    for phase, arms in ARMS.items():
        for arm in arms:
            c = configurations()[phase + ("-" + arm if arm else "")]
            dx = 0.08 / c["cells_per_chord"]
            dt = c["dt_s"]
            speed = c["speed_m_s"]
            sound = dx / (dt * np.sqrt(3))
            nz = round(0.23 / dx)
            mirror = arm == "mirror"
            m = dict(
                material=dict(E=E, nu=NU, density=DRY),
                lattice_sound_m_s=sound,
                lattice_inflow_mach=speed / sound,
                acoustic_phase_60_rad=2 * np.pi * 60 * 0.08 / sound,
                release_deflection_m=0 if speed else 20e-6,
                reference_area_m2=0.0112,
                reference_velocity_m_s=1,
                mirrored_specimens=4 if mirror else 2,
                astra=dict(
                    dx=dx,
                    dt=dt,
                    rho=1000,
                    nu=1e-6,
                    velocity=[speed, 0, 0],
                    shape=[round(0.6 / dx) + 1, 2 * nz, 2 * nz if mirror else nz],
                    boundary=arm if arm in ("channel", "open") else "radiation",
                    cs=0.16,
                    collision="recursive",
                    ramp_steps=c["ramp_steps"],
                    gust_amplitude=0,
                ),
            )
            validate(c, m, phase, arm)
            with pytest.raises(ValueError, match="duration"):
                validate(dict(c, steps=40), m, phase, arm)
            with pytest.raises(ValueError, match="stiffness"):
                validate(c, dict(m, material=dict(m["material"], E=3.1e9)), phase, arm)
