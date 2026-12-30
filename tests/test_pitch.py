"""Checks of hinge kinematics, virtual work, time stepping and energy sign."""

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.cli import execute
from terra.mesh import wing
from terra.pitch import Hinge, Pitch, pitch_case, summarize
from terra.study import estimate
from terra.viewer import model
from tools.pitch_matrix import case, pilot


def setup_foil(**kw):
    raw = case(**kw)
    raw.pop("kind")
    c, p = pitch_case(raw)
    return c, p, Hinge(c, p, p.geometry(c))


def test_thickness_and_angle():
    c, p, d = setup_foil()
    mesh = p.geometry(c)
    raw = wing(c.chord_m, c.span_m, 0, c.shape)
    dy = mesh.points[:, 1] - raw.points[:, 1]
    assert np.all(dy == 0)
    a = np.deg2rad(c.alpha_deg)
    assert_allclose(np.cos(a) * d.z + np.sin(a) * d.x, 1.25 * raw.points[:, 2], atol=2e-17)
    assert_allclose(np.cos(a) * d.x - np.sin(a) * d.z, raw.points[:, 0] - c.chord_m / 2, atol=2e-17)
    assert estimate(case())["thickness_cells"] == pytest.approx(2.4)
    assert d.inertia == pytest.approx(1.55 * 0.5 * c.rho_kg_m3 * c.span_m * c.chord_m**4)
    _, _, diff = setup_foil(wall="diffuse")
    assert 0 < diff.displaced < diff.dry and diff.inertia < d.inertia


@pytest.mark.parametrize("angle", [0.0, 0.4, -1.2, 3.8])
def test_current_moment_arm_and_centripetal_acceleration(angle):
    _, _, d = setup_foil()
    f = np.random.default_rng(118).normal(size=d.solid.points.shape)
    a = d.state(angle, -2.5, 1.7)
    x = d.solid.points + a.u - [d.axis, 0, 0]
    assert_allclose(x[:, 0] ** 2 + x[:, 2] ** 2, d.x**2 + d.z**2, atol=2e-18)
    e = np.array([0.0, 1.0, 0.0])
    assert_allclose(a.v, -2.5 * np.cross(e, x), atol=1e-16)
    assert_allclose(a.a, 1.7 * np.cross(e, x) - 2.5 * np.cross(e, a.v), atol=3e-16)
    moment = d.moment(f, angle)
    assert_allclose(moment, np.cross(x, f).sum(axis=0)[1], rtol=1e-12)
    assert_allclose((f * a.v).sum(), a.rate * moment, rtol=1e-12)


def test_hinge_dry_motion_and_discrete_work():
    _, _, d = setup_foil(mode="free", n=8)
    f = np.zeros_like(d.solid.points)
    w = np.sqrt(d.stiffness / d.inertia)
    old = d.state(0.3, 0, -0.3 * w * w)
    initial = d.energy(old)
    for _ in range(150):
        old = d.trial(old, f)
    assert_allclose(old.angle, 0.3 * np.cos(300 * np.arctan(w * d.dt / 2)), atol=1e-12)
    assert_allclose(d.energy(old), initial, rtol=2e-12)
    f[-1] = [1.0, 0.0, 0.3]
    new = d.trial(old, f)
    moment = d.moment(f, new.angle)
    expected = d.energy(old) + 0.5 * moment * (new.angle - old.angle)
    assert_allclose(d.energy(new), expected, rtol=2e-12)
    assert_allclose(d.inertia * new.acceleration + d.stiffness * new.angle, moment, atol=1e-13)


def test_motion_and_power_over_complete_periods():
    p = Pitch(mode="forced", reduced_speed=4.25, rise_cycles=0.8)
    for t in [0.3, 1.0, 2.3, 5.5]:
        h = 1e-5
        q, w, a = p.motion(t)
        u, v = p.motion(t - h), p.motion(t + h)
        assert_allclose((v[0] - u[0]) / (2 * h), w, atol=2e-10)
        assert_allclose((v[1] - u[1]) / (2 * h), a, atol=2e-10)
    t = np.linspace(0.0, 25.7, 5007)
    q, w, _ = np.asarray([p.motion(ti) for ti in t]).T
    y = np.column_stack((t, np.rad2deg(q), 0 * t, 0 * t, -w, -w * w, -w * w, 0 * t, 0 * t))
    a = summarize(y, p, 0.0)
    assert len(a["cycles"]) == 6
    assert a["power_sign"] == "negative"
    assert a["last_three_mean_power"] == pytest.approx(
        -0.5 * (np.deg2rad(5) * 2 * np.pi / 4.25) ** 2, rel=1e-6
    )
    assert a["last_three_amplitude_deg"] == pytest.approx(5.0, rel=1e-5)
    x = np.linspace(0.0, 60.0, 15001)
    y = np.zeros((len(x), 9))
    y[:, 0] = x
    y[:, 1] = 4 + 28 * np.sin(x * np.pi / 3)
    r = summarize(y, Pitch(mode="free"), 0.0)
    assert r["last_three_period_chords"] == pytest.approx(6.0)
    assert r["last_three_amplitude_deg"] == pytest.approx(28.0)
    assert r["last_three_midrange_deg"] == pytest.approx(4.0)


def test_configuration_and_cost(tmp_path):
    for mode in ("forced", "free"):
        cfg = case(mode)
        assert cfg == json.loads(
            (Path(__file__).resolve().parents[1] / f"cases/pitch-{mode}.json").read_text()
        )
        cost = estimate(cfg)
        assert cost["reynolds"] == pytest.approx(1000)
        assert cost["structural_cells"] == 0
    for field, val in (
        ("mode", "x"),
        ("inertia", 0),
        ("axis_fraction", -0.01),
        ("reduced_speed", np.nan),
    ):
        with pytest.raises(ValueError):
            Pitch(**{"mode": "forced", field: val})
    for param in (
        dict(gust_amplitude_m_s=0.2, gust_frequency_Hz=4),
        dict(checkpoint_every=100),
        dict(displaced_mass=True),
        dict(marker_kernel="linear"),
    ):
        with pytest.raises(ValueError):
            estimate(dict(case(), **param))


@pytest.mark.astra
@pytest.mark.parametrize(
    ("mode", "wall"),
    [("fixed", "sharp"), ("forced", "sharp"), ("free", "sharp"), ("free", "diffuse")],
)
def test_pitch_end_to_end(tmp_path, mode, wall):
    module = pytest.importorskip("astra_les")
    if wall == "sharp" and not hasattr(module.Flow, "trial_surface"):
        pytest.skip("requires sharp link support")
    cfg = pilot(case(mode=mode, threads=1, n=8, shape=(12, 6, 2), wall=wall))
    out = tmp_path / "test"
    summary = execute(cfg, out)
    assert np.isfinite(summary["mean_CL"])
    assert estimate(cfg, out)["projected_wall_s"] > 0
    data = np.genfromtxt(out / "history.csv", names=True, delimiter=",")
    if mode == "fixed":
        assert summary["peak_pitch_deg"] == 0
    else:
        assert summary["peak_pitch_deg"] > 0
    if mode == "free":
        assert 0 < summary["max_ratio"] <= 1
        assert summary["max_energy_error_J"] < 1e-12
        assert np.all(data["iterations"][:30] == 0) and np.all(data["iterations"][30:] >= 2)
        assert abs(data["work_J"][-1]) > 0
    else:
        assert "max_ratio" not in summary
    assert model(out)["flow"]["chord"] == cfg["chord_m"]


@pytest.mark.astra
def test_forced_spectra_remove_only_imposed_pitch(tmp_path):
    pytest.importorskip("astra_les")
    from terra.wake import analyze_wake

    cfg = pilot(case(n=8, shape=(10, 6, 2), threads=1, wall="diffuse"))
    cfg["pitch"].update(reduced_speed=0.75)
    cfg.update(steps=550, wake_interval=4)
    execute(cfg, tmp_path / "driver")
    with pytest.raises(ValueError, match="pitch transition"):
        analyze_wake(tmp_path / "driver", after=0)
    summary = analyze_wake(tmp_path / "driver")
    assert summary["removed_fundamental_Hz"] == pytest.approx(
        cfg["speed_m_s"] / cfg["chord_m"] / 0.75
    )
