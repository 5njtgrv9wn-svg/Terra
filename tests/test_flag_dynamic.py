import csv
import json

import numpy as np
import pytest

from terra.finite_dynamics import FiniteNewmark
from terra.flag_compare import REVISED, comparison
from terra.flag_diagnostics import _interior, _wave, check_frames
from terra.flag_dynamic import DynamicFlag, _Channel, _model, run_flag_dynamic
from terra.flag_plane import LayerNewmark, _PositiveLayer
from terra.mesh import block
from terra.output import Run


def test_fsi2_geometry_and_consistent_displaced_mass():
    c = DynamicFlag(cells_per_diameter=10, elements=(24, 4))
    assert c.flow_options["shape"] == (251, 1, 41)
    assert c.flow_options["ramp_steps"] * c.dt == pytest.approx(2.0)
    assert c.flow_options["velocity"] == (1.0, 0.0, 0.0)
    assert c.flow_options["cs"] == 0
    mesh, solid, displaced, _, _, _ = _model(c)
    tip = mesh.indices[-1, :, 2]
    np.testing.assert_allclose(mesh.points[tip].mean(axis=0), [0.6, 0, 0.2])
    assert solid.materials[0].density == 10000
    assert np.all(solid.fixed[mesh.nodes("x-")])
    assert np.all(solid.fixed[:, 1])
    assert not solid.enhanced
    assert displaced.sum() == pytest.approx(1000 * solid.volumes.sum())
    a = np.random.default_rng(5).normal(size=solid.points.shape)
    a[solid.fixed] = 0
    effective = (solid.M @ a.ravel()).reshape(-1, 3).sum(axis=0)
    np.testing.assert_allclose(effective, 9 * (displaced @ a))
    for change in [dict(modes=2, enrich=3), dict(duration_s=0), dict(cells_per_diameter=15)]:
        with pytest.raises(ValueError):
            DynamicFlag(**change)


def test_stationary_cylinder_and_open_skin_pressure_transfer():
    c = DynamicFlag(cells_per_diameter=10, elements=(24, 4))
    mesh, _, _, beam, cyl, cyl_area = _model(c)
    pressure = 250.0

    class Pressure:
        def trial(self, positions, velocities, areas):
            np.testing.assert_array_equal(positions[beam.count :], cyl)
            np.testing.assert_array_equal(velocities[beam.count :], 0)
            np.testing.assert_array_equal(areas[beam.count :], cyl_area)
            raw = np.zeros_like(positions)
            raw[: beam.count] = pressure * wall.area[:, None] * wall.normal
            return raw

    channel = _Channel(Pressure(), beam, cyl, cyl_area)
    u = np.zeros_like(mesh.points)
    u[:, 2] = 0.015 * (mesh.points[:, 0] - 0.25)
    wall = channel.wall(u, 0.5 * u)
    args = (wall.position, wall.velocity, wall.area)
    force = channel.distribute(channel.trial(*args))
    np.testing.assert_allclose(force, -beam.pressure(pressure, wall=wall), atol=1e-16)
    channel.interior_pressure = pressure
    np.testing.assert_allclose(channel.trial(*args), 0.0, atol=1e-16)


def test_affine_interpolation_of_interior_velocity():
    x, z = np.indices((10, 5)) * 0.01
    z += 0.005
    velocity = np.stack((2 * x, 0 * z, -3 * z), axis=2)
    center = np.array([[0.041, 0.0, 0.026], [0.025, 0.0, 0.023]])
    spread, relative = _interior(0.01, center, center * [2, 0, -3], x + z, velocity)
    assert spread == pytest.approx(0.019)
    assert relative < 1e-30


def test_outlet_acoustic_diagnostic_checks_amplitude_and_phase():
    dx, dt = 0.01, 0.0004
    c = dx / (np.sqrt(3.0) * dt)
    t, x = np.linspace(0.25, 1.45, 41), np.linspace(0, 2.5, 251)
    omega = 2 * np.pi * 1.91
    phase = 2 * omega * t + 0.34
    velocity = np.zeros((len(t), len(x), 2, 3))
    velocity[:, -1, :, 0] = (1.0 + 0.02 * np.cos(phase))[:, None]
    p = -1000 * c * 0.02 * np.outer(np.sin(phase), np.sin(2 * omega / c * (2.5 - x)))
    p += 450 * np.sin(omega * t)[:, None] + 1200
    answer = _wave(t, dx, dt, 1.91, p[:, :, None], velocity)
    assert answer["outlet_velocity_amplitude_m_s"] == pytest.approx(0.02)
    assert answer["relative_complex_pressure_error"] < 1e-12
    assert _wave(t, dx, dt, 1.91, -p[:, :, None], velocity)[
        "relative_complex_pressure_error"
    ] == pytest.approx(2.0)


def test_layer_certificate_rejects_interior_fold_and_cannot_reuse_stale_geometry():
    mesh = block((1, 1, 1), (1, 1, 1))
    modes = np.zeros((1, *mesh.points.shape))
    # Turning only the top plane through 180 degrees preserves its face
    # orientation but collapses all x,z edges at the interior midplane.
    top = mesh.nodes("y+")
    modes[0, top] = mesh.points[top] * [-2, 0, -2]
    test = _PositiveLayer(mesh.points, mesh.cells, modes)
    assert test.certify(np.zeros(1), mesh.points)
    assert test.near(np.array([0.01]))
    assert not test.near(np.ones(1))
    assert not test.certify(np.ones(1), mesh.points + modes[0])
    modes[0, 0, 1] = 0.001
    with pytest.raises(ValueError, match="fixed y"):
        _PositiveLayer(mesh.points, mesh.cells, modes)


def test_layer_shortcut_preserves_nonlinear_force_and_tangent_and_detects_inversion():
    c = DynamicFlag(cells_per_diameter=10, elements=(28, 4))
    _, solid, *_ = _model(c)
    basis = solid.modes(5)
    original = FiniteNewmark(solid, c.dt, modes=basis, enrich=3)
    layer = LayerNewmark(solid, c.dt, modes=basis, enrich=3)
    rng = np.random.default_rng(12)
    # Force the layer-specific check even at small amplitudes.
    layer._poly.bounds = None
    for _ in range(12):
        q = rng.normal(size=len(layer.basis)) * 0.00002
        u = layer.expand(q)
        quad = original.finite.gauss(u)
        assert np.linalg.det(quad.F).min() > 0
        for value, reference in zip(layer.elastic(q), original.elastic(q)):
            np.testing.assert_array_equal(value, reference)
    assert layer.layer.center is not None
    mode = np.zeros(len(layer.basis))
    mode[-1] = 10.0
    with pytest.raises(ValueError, match="invalid deformed"):
        layer.elastic(mode)


def _periodic():
    t = 0.001 * np.arange(1, 35001)
    signals = dict(
        time_s=t,
        iterations=np.full(len(t), 3),
        ratio=np.full(len(t), 0.7),
        slip_rms_m_s=np.full(len(t), 0.001),
        mass_flux_imbalance=np.sin(2 * np.pi * 1.93 * t),
    )
    for i, (key, (mid, amp, frequency)) in enumerate(REVISED.items()):
        signals[key] = mid + amp * np.sin(2 * np.pi * frequency * t + i)
    signals["raw_drag_N_m"] = 0.7 * signals["drag_N_m"]
    signals["raw_lift_N_m"] = 0.4 * signals["lift_N_m"]
    return signals


def test_comparison_independent_frequencies_and_settling():
    signals = _periodic()
    result = comparison(**signals)
    assert result["settled"] and result["passed"]
    for key, (mid, amp, hz) in REVISED.items():
        measured = result["metrics"][key]
        assert measured["frequency_Hz"] == pytest.approx(hz, rel=5e-4)
        assert measured["amplitude"] == pytest.approx(amp, rel=1e-4)
        assert measured["midrange"] == pytest.approx(mid, abs=amp * 1e-4)
    assert result["metrics"]["raw_lift_N_m"]["revised"]["amplitude_pass"] is False
    assert result["metrics"]["tip_z_m"]["original"]["reference_frequency_Hz"] == 2.0
    assert not comparison(**{k: v[:12000] for k, v in signals.items()})["passed"]
    assert not comparison(**{k: v[:1200] for k, v in signals.items()})["settled"]
    signals["lift_N_m"] += 28.0
    assert not comparison(**signals)["passed"]
    signals["lift_N_m"][-2000:] *= 0.4
    assert not comparison(**signals)["settled"]
    signals["time_s"][50] = 1.0
    with pytest.raises(ValueError, match="equally spaced"):
        comparison(**signals)


@pytest.mark.astra
def test_transient_fsi2_two_solver_restart(tmp_path):
    pytest.importorskip("astra_les")
    base = dict(
        elements=(24, 4),
        cells_per_diameter=10,
        modes=4,
        enrich=2,
        threads=1,
        snapshots=2,
        checkpoint_s=0.01,
    )

    def solve(folder, duration, restart=None, **extra):
        params = dict(base, duration_s=duration, **extra)
        with Run(tmp_path / folder, dict(kind="flag-dynamic", **params)) as run:
            return run_flag_dynamic(run, restart=restart, **params)

    solve("first", 0.03)
    first = tmp_path / "first" / "restart"
    result = solve("restart", 0.06, first)
    assert not result["passed"]
    assert result["max_ratio"] <= 1.0
    assert result["steps"] == 150
    assert result["all_steps_converged"]
    assert result["max_abs_tip_z_m"] > 0
    checks = check_frames(tmp_path / "restart")
    assert checks["max_support_error_m"] == 0
    assert checks["min_gauss_detF"] > 0.99
    assert checks["max_plane_mismatch_m"] < 1e-12
    assert checks["max_energy_reconstruction_error_J"] < 1e-12
    assert checks["max_projected_residual_over_peak_load"] < 1e-4
    solve("full", 0.06)
    with (
        np.load(tmp_path / "restart" / "fields.npz") as a,
        np.load(tmp_path / "full" / "fields.npz") as b,
    ):
        assert a["velocity"].shape == (2, 251, 41, 3)
        assert a["pressure"].shape == (2, 251, 41)
        assert np.all(a["u"][:, :, 1] == 0.0)
        for key in ("u", "v", "a", "force", "velocity", "pressure", "density"):
            np.testing.assert_array_equal(a[key][-1], b[key][-1])
    with (
        np.load(tmp_path / "restart" / "trace.npz") as a,
        np.load(tmp_path / "full" / "trace.npz") as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    with open(tmp_path / "restart" / "history.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 75 and int(rows[0]["step"]) == 76
    assert json.loads((first / "index.json").read_text())["step"] == 75
    with pytest.raises(ValueError, match="incompatible"):
        solve("bad", 0.06, first, displaced_mass=False)
    with open(next(first.glob("*-fluid.npz")), "ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="hash mismatch"):
        solve("corrupt", 0.06, first)
