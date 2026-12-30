"""Check the published dimensional rig independently of Terra's strip matrices."""

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg, optimize, special

from terra.mount import MountedWing
from terra.wing import WingCase, build_wing
from tools.sodja import analytical, case, compare, main


def _physical(config):
    if config == "gjerek":
        # Gjerek's measured J already refers to the pitch pivot.
        return (
            np.array([[1.718, 0.027761], [0.027761, 0.00192]]),
            np.diag([873.0, 0.6]),
            np.diag([0.8, 0.0038]),
        )
    # Dimensions in h, theta. The support mass does not rotate and only
    # the airfoil's 0.622 kg enters the parallel-axis correction.
    m = np.array([[1.063, 0.001866], [0.001866, 0.001925598]])
    k = np.diag([710.0, 1.65 if config == 1 else 3.14])
    c = np.diag([1.5, 0.0066 if config == 1 else 0.0035])
    return m, k, c


def _dimensional(config, speed, omega):
    """Sodja eqs. 2–3, integrating dimensional lift and moment over the span."""
    b, span, rho = 0.08, 0.36, 1.225
    ea = 0.04 if config == "gjerek" else 0.064
    a = ea / b - 1
    k = omega * b / speed
    h0, h1 = special.jv([0, 1], k) - 1j * special.yv([0, 1], k)
    wake = h1 / (h1 + 1j * h0)
    s = 1j * omega
    mass, springs, damp = _physical(config)
    z = springs + s * damp + s**2 * mass
    for i, (h, pitch) in enumerate(np.eye(2)):
        # Noncirculatory part plus the unsteady circulatory contribution.
        downwash = s * h + (speed + b * (0.5 - a) * s) * pitch
        lift = np.pi * rho * span * b**2 * (s * s * h + (speed * s - a * b * s * s) * pitch)
        lift += 2 * np.pi * rho * span * b * speed * wake * downwash
        quarter = (
            -np.pi
            * rho
            * span
            * b**3
            * (0.5 * s * s * h + (speed * s + (0.125 - 0.5 * a) * b * s * s) * pitch)
        )
        z[:, i] -= [-lift, quarter + (ea - 0.04) * lift]
    return z


@pytest.mark.parametrize(
    ("config", "geom"),
    [(1, "section"), (1, "wing"), (2, "section"), (2, "wing"), ("gjerek", "section")],
)
def test_case_and_dry_support(config, geom):
    label = "gjerek" if config == "gjerek" else f"sodja-{config}"
    fixture = Path(__file__).parents[1] / f"cases/{label}-{geom}.json"
    cfg = json.loads(fixture.read_text())
    assert cfg == case(config, section=geom == "section")
    cfg.pop("kind")
    c = WingCase(**cfg)
    assert c.dt * c.ramp_steps == pytest.approx(0.08, abs=c.dt / 2)
    assert c.dt * c.steps == pytest.approx(1.8, abs=c.dt / 2)
    mesh, _, solid = build_wing(c)
    dyn = MountedWing(c, solid, solid.modes(0), 0.0)
    m, k, damp = _physical(config)
    scale = np.diag([0.08, 1.0])
    for got, ref in zip([dyn.dry_M, dyn.K, dyn.C], [m, k, damp]):
        assert_allclose(got, scale @ ref @ scale, rtol=1e-13)
    assert_allclose(dyn.frequencies, np.sqrt(linalg.eigvalsh(k, m)) / (2 * np.pi))
    assert_allclose((dyn.dry_M - dyn.M)[0, 0], 1.225 * sum(solid.volumes) * 0.08**2)
    # Restore physical mass before an unsteady analytical comparison.
    strips = dyn.strips(mesh, 1.225)
    for u, w in [(9, 25), (21, 29)]:
        z = _dimensional(config, u, w)
        assert_allclose(strips.dynamic_stiffness(u, w), scale @ z @ scale, atol=1e-13)


@pytest.mark.parametrize("config", [1, 2, "gjerek"])
def test_neutral_root_and_signed_phase(config):
    def fun(x):
        det = np.linalg.det(_dimensional(config, *x))
        return [det.real, det.imag]

    # Initial guesses from the static divergence and dry frequencies only.
    mass, k, _ = _physical(config)
    lo, hi = np.sqrt(linalg.eigvalsh(k, mass))
    limit = (
        6 * 0.08 * hi
        if config == "gjerek"
        else np.sqrt(k[1, 1] / (np.pi * 1.225 * 0.16 * 0.36 * 0.024))
    )
    root = optimize.least_squares(
        fun,
        [0.65 * limit, np.sqrt(lo * hi)],
        bounds=([0.1 * limit, lo * 0.8], [limit, hi * 1.2]),
        xtol=1e-13,
    )
    assert root.success and np.linalg.norm(fun(root.x)) < 1e-7
    speed, w = root.x
    z = _dimensional(config, speed, w)
    ratio = -0.08 * z[1, 0] / z[1, 1]
    r = analytical(config)
    if config == "gjerek":
        assert r["divergence_m_s"] is None
        assert set(r["prediction_minus_experiment"]) == {"speed_percent"}
    else:
        assert limit == pytest.approx(r["divergence_m_s"])
    got = r["theodorsen"]
    assert speed == pytest.approx(got["speed_m_s"], rel=1e-9)
    assert w / (2 * np.pi) == pytest.approx(got["frequency_Hz"], rel=1e-9)
    assert abs(ratio) == pytest.approx(got["ratio"], rel=1e-9)
    assert np.angle(ratio, deg=True) == pytest.approx(got["phase_deg"], rel=1e-9)


@pytest.mark.parametrize("config", [1, 2, "gjerek"])
def test_rigid_force_arm_and_damped_free_motion(config):
    """Verify acceleration and phase against a dimensional matrix exponential."""
    cfg = case(config, wall="sharp", speed=8, cells=8)
    cfg.pop("kind")
    cfg["shape"] = [4, 1, 2]
    c = WingCase(**cfg)
    mesh, _, solid = build_wing(c)
    dyn = MountedWing(c, solid, solid.modes(0), 0)
    m, k, damping = _physical(config)
    x, _, z = mesh.points[-1]
    f = np.zeros_like(mesh.points)
    f[-1] = [0.03, 0, -0.08]
    ea = 0.04 if config == "gjerek" else 0.064
    physical = [0.08, z * 0.03 + (x - ea) * 0.08]
    y = dyn.trial(dyn.initial(), f)
    acc = np.linalg.solve(m + c.dt * damping / 2 + (c.dt / 2) ** 2 * k, physical)
    assert_allclose(y.qa * [0.08, 1], acc, rtol=1e-12)
    # Initialize a force-free motion from dimensional data and compare all
    # four coordinates at the same physical time.
    velocity = np.array([0.002, -0.013])
    v0 = velocity / [0.08, 1]
    a0 = np.linalg.solve(m, -damping @ velocity) / [0.08, 1]
    y = dyn._state(np.zeros(2), v0, a0)
    f[:] = 0
    for _ in range(400):
        y = dyn.trial(y, f)
    state = np.zeros((4, 4))
    state[:2, 2:] = np.eye(2)
    state[2:, :] = -np.linalg.solve(m, np.hstack([k, damping]))
    exact = linalg.expm(400 * c.dt * state) @ np.r_[0, 0, velocity]
    assert_allclose(np.r_[y.q, y.qv] * [0.08, 1, 0.08, 1], exact, rtol=0, atol=1e-7)


def test_generator_preserves_hardware_and_excitation(tmp_path):
    out = tmp_path / "sweep"
    main(
        [
            "generate",
            str(out),
            "--config",
            "2",
            "--geometry",
            "both",
            "--speeds",
            "13",
            "22.5",
            "--cells",
            "16",
            "32",
            "--wall",
            "sharp",
            "--lattice",
            "0.03",
            "0.06",
            "--rho",
            "1.2",
        ]
    )
    cases = sorted(out.glob("*.json"))
    assert len(cases) == 16
    for path in cases:
        cfg = json.loads(path.read_text())
        cfg.pop("kind")
        c = WingCase(**cfg)
        assert c.wall == "sharp" and not c.displaced_mass
        assert c.threads == (1 if c.section_only else 5)
        assert c.dt * c.ramp_steps == pytest.approx(0.08, abs=c.dt / 2)
        assert c.dt * c.steps == pytest.approx(1.8, abs=c.dt / 2)
        assert c.mount["mass_ratio"] * np.pi * c.rho_kg_m3 * 0.08**2 * 0.36 == pytest.approx(1.063)
        assert c.gust_amplitude_m_s == 0.03


def test_gjerek_and_sodja_keep_separate_default_sweeps(tmp_path):
    out = tmp_path / "sweeps"
    main(["generate", str(out), "--config", "1", "gjerek"])
    gjerek = [json.loads(p.read_text()) for p in out.glob("gjerek-*.json")]
    sodja = [json.loads(p.read_text()) for p in out.glob("sodja-1-*.json")]
    assert {8.6, 9.0, 9.6} <= {entry["speed_m_s"] for entry in gjerek}
    assert {15.2, 15.3, 15.4} <= {entry["speed_m_s"] for entry in sodja}
    assert all(entry["mount"]["x_ea"] == pytest.approx(0.25) for entry in gjerek)
    assert all(entry["mount"]["x_ea"] == pytest.approx(0.4) for entry in sodja)


def _synthetic(path, speed, config=1):
    # Two simultaneous modes with deliberately different signs of growth.
    # The weaker joint mode leads plunge. The strong mode lags by 135°.
    cfg = case(config, speed=speed, cells=8, lattice=0.09)
    dt = cfg["chord_m"] * cfg["lattice_speed"] / (speed * cfg["cells_per_chord"])
    n = cfg["steps"]
    steps = np.arange(1, n + 1)
    t = steps * dt
    wave1 = np.exp((-0.55 + 2j * np.pi * 3.9) * t + 0.42j)
    wave2 = 0.22 * np.exp((0.1 + 2j * np.pi * 6.2) * t - 0.31j)
    h = (wave1 + wave2).real * 0.08e-3
    pitch = np.rad2deg(
        (0.75 * np.exp(-1j * 3 * np.pi / 4) * wave1 + 1.2 * np.exp(1j * np.pi / 6) * wave2).real
        * 1e-3
    )
    data = np.column_stack([steps, t, np.where(t < 0.1, 0.01, 0), h, pitch, 0.5 + 0 * t])
    (path / "case.json").write_text(json.dumps(cfg))
    (path / "status.json").write_text('{"status":"complete"}')
    np.savetxt(
        path / "history.csv",
        data,
        delimiter=",",
        header="step,time_s,gust_m_s,plunge_m,pitch_deg,ratio",
        comments="",
    )
    return cfg


@pytest.mark.parametrize("speed", [15.2, 15.3])
def test_complex_pitch_plunge_ratio_after_pulse(tmp_path, speed):
    cfg = _synthetic(tmp_path, speed)
    r = compare(tmp_path)
    assert (r["experimental_onset"] is not None) == (speed == 15.3)
    assert r["observed_response"] == ("decay" if speed == 15.2 else None)
    for name in ["full", "late"]:
        results = r[name]["fits"]
        assert len(results) > 0
        fit = results[-1]
        assert "competing modes" in fit["issues"]
        strong, weak = fit["oscillatory"][:2]
        assert not strong["weak"] and not weak["weak"]
        for mode, ref in [(strong, [3.9, -0.55, 0.75, -135]), (weak, [6.2, 0.1, 1.2, 30])]:
            assert_allclose(
                [mode[k] for k in ("frequency_Hz", "growth_per_s", "ratio", "phase_deg")],
                ref,
                atol=1e-5,
            )
            assert ("minus_experimental_onset" in mode) == (speed == 15.3)
    with pytest.raises(ValueError, match="pulse"):
        compare(tmp_path, after=0.099)
    cfg["mount"]["mass_ratio"] *= 1.01
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="inertia"):
        compare(tmp_path)


def test_gjerek_has_speed_and_trend_targets_only(tmp_path):
    _synthetic(tmp_path, 9.0, config="gjerek")
    result = compare(tmp_path)
    assert result["experimental_onset"] == {"speed_m_s": 9.0}
    assert result["observed_response"] == "approximately constant"
    for fit in result["full"]["fits"]:
        assert all("minus_experimental_onset" not in mode for mode in fit["oscillatory"])


@pytest.mark.parametrize("config", [1, 2])
def test_printed_modes_retain_force_and_moment_residuals(config):
    from tools.sodja import REPORTED_MODES, reported_balance

    report = reported_balance(config)
    for key in ("lift_N", "pivot_moment_Nm"):
        assert_allclose(report["terra_neutral"][key]["difference"], [0, 0], atol=1e-10)
    for name, (u, f, pitch) in REPORTED_MODES[config].items():
        z = _dimensional(config, u, 2 * np.pi * f)
        defect = z @ [0.08, pitch] * [-1, 1]
        for key, target in zip(("lift_N", "pivot_moment_Nm"), defect):
            row = report[name][key]
            assert_allclose(complex(*row["difference"]), target, atol=1e-12)
            ratio = complex(*row["required_over_theodorsen"])
            assert_allclose(ratio * complex(*row["theodorsen"]), complex(*row["required"]))
    assert abs(complex(*report["pfm"]["pivot_moment_Nm"]["difference"])) > 0.35
