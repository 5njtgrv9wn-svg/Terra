"""Small SI and analytic controls. No ASTRA library or archived CFD data needed."""

import json

import numpy as np
import pytest

from tools.work_budget import (
    analyze,
    available,
    integral,
    nodal_check,
    release,
    spring_budget,
    wall_balance,
)


def test_exact_window():
    t = np.array([0.0, 0.1, 0.7, 1.8])
    assert integral(t, 2 * t + 1, 0.2, 1.6) == pytest.approx(1.6**2 + 1.6 - 0.2**2 - 0.2)
    with pytest.raises(ValueError, match="window"):
        integral(t, t, 0, 2)


def test_wall_mass_interval_is_piecewise_constant():
    # Half the first step plus all of the second. The last step is excluded.
    error = np.array([2.0, -1.0, 8.0])
    d = dict(
        time_s=np.arange(1.0, 4.0),
        wall_mass_error_kg=error,
        wall_mass_correction_kg=-error,
        volume_m3=np.ones(3),
    )
    c = dict(rho_kg_m3=2.0, speed_m_s=1.0, chord_m=0.5, span_m=2.0)
    r = dict(kind="prescribed", window_chords=[1.0, 4.0])
    y = wall_balance(d, c, r)
    assert y["before"] == pytest.approx(0.0)
    assert y["mean_abs_before"] == pytest.approx(2 / 3)
    assert y["max_abs_after"] == 0
    d["wall_mass_correction_kg"][1] = 0
    with pytest.raises(ValueError, match="wall correction"):
        wall_balance(d, c, r)


def test_prescribed_load_pair_and_si_axes(tmp_path):
    # Opposite vertical loads on two chord stations supply a known couple.
    # The remaining lift and drag act at the moving quarter chord.
    n, T, U, chord, rho, span = 20, 2.0, 4.0, 0.2, 2.0, 0.4
    count = 3200
    case = dict(
        kind="pitch",
        pitch=dict(mode="forced", reduced_speed=T, hold_chords=0.0),
        chord_m=chord,
        span_m=span,
        speed_m_s=U,
        rho_kg_m3=rho,
        alpha_deg=15.0,
        wall="diffuse",
        steps=count,
        lattice_speed=0.05,
        cells_per_chord=n,
    )
    tau = np.arange(1, count + 1) * 0.05 / n
    time = tau * chord / U
    qS = 0.5 * rho * U**2 * span * chord
    unit = qS * chord
    meta = dict(
        lattice_dt_s=time[0],
        reference_area_m2=chord * span,
        pitch_axis_x_m=0.5 * chord,
        moment_unit_Nm=unit,
        displaced_inertia_kg_m2=1e-4,
        release_step=0,
    )
    status = dict(status="complete", samples=count)
    for name, obj in [("case", case), ("metadata", meta), ("status", status)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))

    psi = 2 * np.pi * tau / T
    a = np.deg2rad(5)
    speed = a * 2 * np.pi / T
    theta, rate = a * np.sin(psi), speed * np.cos(psi)
    incidence = np.deg2rad(15) + theta
    acc = -((2 * np.pi * U / (T * chord)) ** 2) * theta
    lift = 0.32 * np.cos(psi) / np.cos(incidence)
    drag = 0.08 * np.cos(psi) / np.sin(incidence)
    cm = 0.04 * np.cos(psi) + 0.07 * np.sin(psi)
    raw = cm - 1e-4 * acc / unit
    d = {k: np.zeros(count) for k in ("work_J", "damping_J", "kinetic_J", "elastic_J")}
    d.update(
        step=np.arange(1, count + 1),
        time_s=time,
        time_chords=tau,
        pitch_deg=np.rad2deg(theta),
        incidence_deg=np.rad2deg(incidence),
        omega_rad_s=rate * U / chord,
        angular_acceleration_rad_s2=acc,
        torque_Nm=unit * raw,
        CL=lift,
        CD=drag,
        CM=raw,
        CM_exterior_estimate=cm,
        power=cm * rate,
        raw_power=raw * rate,
    )
    np.savetxt(
        tmp_path / "history.csv",
        np.array(list(d.values())).T,
        delimiter=",",
        header=",".join(d),
        comments="",
    )

    def coords(alpha):
        arm = np.array([-0.25, 0.25]) * chord
        return np.stack(
            [0.5 * chord + np.cos(alpha) * arm, np.zeros_like(alpha * arm), -np.sin(alpha) * arm],
            axis=-1,
        )

    points = coords(np.deg2rad(15))
    idx = np.arange(19, count, 20)
    u = coords(incidence[idx, None]) - points
    force = np.zeros_like(u)
    couple = 2 * (raw - 0.1 * np.cos(psi)) / np.cos(incidence)
    force[:, 0, 0] = qS * drag[idx]
    force[:, 0, 2] = qS * (lift + couple)[idx]
    force[:, 1, 2] = -qS * couple[idx]
    np.savez(tmp_path / "fields.npz", step=idx + 1, points=points, u=u, force=force)
    r = analyze(tmp_path)
    assert r["window_chords"] == [2.0, 8.0]
    assert r["net"] == pytest.approx(0.04 * speed / 2)
    assert r["lift_arm"] == pytest.approx(0.08 * speed / 2)
    assert r["drag_arm"] == pytest.approx(0.02 * speed / 2)
    assert r["quarter"] == pytest.approx(-0.06 * speed / 2)
    assert r["displaced"] == pytest.approx(0, abs=2e-15)
    assert r["nodal"]["quarter"] == pytest.approx(r["quarter"])
    assert r["nodal"]["from_Fx"] == pytest.approx(0, abs=2e-15)
    assert max(abs(x) for x in r["half_step_delta"]) > 0
    # Wrong geometry must fail even if the history still balances internally.
    np.savez(tmp_path / "fields.npz", step=idx + 1, points=points, u=-u, force=force)
    with pytest.raises(ValueError, match="nodal torque"):
        analyze(tmp_path)


def test_spring_energy_and_reference_moment(tmp_path):
    # Manufactured trajectory. Plunge consumes half the positive pitch work.
    t = np.arange(1, 201) / 200
    chord, pivot, unit = 0.08, 0.4, 0.035
    gamma = 0.6
    theta = 0.012 * np.exp(gamma * t)
    arm = (pivot - 0.25) * chord
    h = arm * theta / 4
    lift = 2 * theta / arm
    energy = theta**2 / 4
    work = np.diff(energy, prepend=0.0)
    zero = np.zeros_like(t)
    d = dict(
        step=np.arange(1, len(t) + 1),
        time_s=t,
        kinetic_J=energy,
        elastic_J=zero,
        pitch_deg=np.rad2deg(theta),
        plunge_m=h,
        lift_N=lift,
        drag_N=zero,
        CL=chord * lift / unit,
        CD=zero,
        CM=-theta / unit,
        generalized_pitch_Nm=theta,
        generalized_plunge_J=-0.5 * chord * lift,
        work_J=work,
        plunge_work_J=-work,
        pitch_work_J=2 * work,
        elastic_work_J=zero,
        damping_J=zero,
        ib_body_J=work.copy(),
        coupling_power_gap_W=zero,
        gust_m_s=zero.copy(),
    )
    # The row ending at the start boundary represents an earlier time interval.
    d["ib_body_J"][59] = 100.0
    c = dict(mount=dict(x_ea=pivot), chord_m=chord)
    r = spring_budget(d, c, unit, 0.3)
    assert r["net"] == pytest.approx(gamma, rel=4e-6)
    assert r["log_rate"] == pytest.approx(gamma)
    assert r["plunge"] == pytest.approx(-r["net"])
    assert r["pitch"] == pytest.approx(2 * r["net"])
    assert r["lift_arm"] == pytest.approx(4 * r["net"])
    assert r["quarter"] == pytest.approx(-2 * r["net"])
    assert r["endpoint_minus_work"] == pytest.approx(0, abs=1e-15)
    points = np.array([[0.25 * chord, 0, 0], [0.75 * chord, 0, 0]])
    u = np.zeros((len(t), 2, 3))
    u[:, :, 2] = -h[:, None] - (points[:, 0] - pivot * chord) * theta[:, None]
    f = np.zeros_like(u)
    f[:, 1, 2] = 2 * theta / chord
    f[:, 0, 2] = lift - f[:, 1, 2]
    path = tmp_path / "spring.npz"
    np.savez(path, step=d["step"], points=points, u=u, v=gamma * u, force=f)
    check = nodal_check(path, c, d, unit, dict(kind="spring", full=r))
    assert check["quarter"] == pytest.approx(-2 * gamma)
    assert sum(check["by_station"]) == pytest.approx(check["quarter"])
    d["gust_m_s"][-1] = 1.0
    with pytest.raises(ValueError, match="unforced"):
        spring_budget(d, c, unit, 0.3)


def test_release_cumulative_work():
    # Constant torque and angular acceleration after a two-sample hold.
    t = np.arange(1, 21) * 0.01
    u = np.maximum(t - t[1], 0.0)
    angle = 0.5 * u**2
    d = dict(
        time_s=t,
        pitch_deg=np.rad2deg(angle),
        omega_rad_s=u,
        work_J=angle,
        kinetic_J=angle,
        damping_J=0 * t,
        elastic_J=0 * t,
    )
    r = release(d, 1, 0.5, 2 + 0 * t, 3 + 0 * t, 0 * t)
    assert r["work_J"] == pytest.approx(0.5 * 0.18**2)
    assert r["quarter_J"] == pytest.approx(-0.5 * r["work_J"])
    assert r["last_three_half_range_deg"] is None
    assert r["closure_J"] == pytest.approx(0.0, abs=1e-15)
    d["work_J"] = np.diff(angle, prepend=0.0)
    with pytest.raises(ValueError, match="hinge work"):
        release(d, 1, 0.5, 2 + 0 * t, 3 + 0 * t, 0 * t)


def test_release_last_three_cycles():
    t = np.arange(411) / 100
    y = np.pi * 2 * t
    d = dict(
        time_s=t,
        pitch_deg=5 * np.sin(y),
        omega_rad_s=np.deg2rad(5) * 2 * np.pi * np.cos(y),
        work_J=0 * t,
        kinetic_J=np.cos(y) ** 2,
        elastic_J=np.sin(y) ** 2,
        damping_J=0 * t,
    )
    r = release(d, 0, 1, 0 * t, 0 * t, 0 * t)
    assert r["last_three_half_range_deg"] == pytest.approx(5)
    assert r["last_cycles"][-1]["window_s"] == pytest.approx([2.25, 3.25])
    assert all(x["work_J"] == 0 for x in r["last_cycles"])


def test_skip_running_only_for_discovery(tmp_path, capsys):
    p = tmp_path / "pitch-sharp-u6-32"
    p.mkdir()
    (p / "status.json").write_text('{"status":"running"}')
    assert not list(available(tmp_path))
    assert "incomplete pitch-sharp-u6-32" in capsys.readouterr().err
    with pytest.raises(ValueError, match="not complete"):
        analyze(p)
