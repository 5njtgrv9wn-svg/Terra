"""Independent checks of three-dimensional lift, memory and stability."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute
from terra.flutter import Strips
from terra.vortex import FiniteWing, Planform, ring


def test_filaments_and_mirrored_wing():
    """Line quadrature, including self and far-wake panels, in physical coordinates."""
    x, w = np.polynomial.legendre.leggauss(64)
    dx, dy = 0.6, 1.1
    corners = np.array([[0, 0, 0], [0, dy, 0], [dx, dy, 0], [dx, 0, 0]])
    for p in [(dx / 2, dy / 2), (-0.8, 1.8), (1.56, -0.01)]:
        integral = 0.0
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            s = 0.5 * (b - a)
            dr = np.r_[p, 0] - a - (x + 1)[:, None] * s
            integral += w @ (np.cross(s, dr)[:, 2] / np.linalg.norm(dr, axis=1) ** 3)
        assert ring(*p, dx, dy) == pytest.approx(-integral / (4 * np.pi), rel=1e-10)
    half = Planform(1.0, 2.0, 3, 5, 3, True)
    full = Planform(1.0, 4.0, 3, 10, 3, False)
    rng = np.random.default_rng(10)
    g = rng.normal(size=(12, 5))
    both = np.concatenate((g[:, ::-1], g), axis=1)
    w = full.influence(0, 12) @ both.ravel()
    actual = half.influence(0, 12) @ g.ravel()
    np.testing.assert_allclose(w.reshape(3, 10)[:, 5:], actual.reshape(3, 5), atol=1e-14)


def test_classical_large_span_response():
    """Recover the steady lift slope and a complex Theodorsen load transfer."""
    span = 1e5
    h, p = np.eye(2)
    base = Strips(b=1.0, a=-0.34, rho=1.0, M=np.eye(2), K=np.eye(2), H=[h], P=[p], weights=[span])
    k = 0.37
    exact = (-base.dynamic_stiffness(1.0, k) + base.K - k * k * base.dry_M) / span
    errors = []
    for m in [8, 16, 32]:
        model = FiniteWing(Planform(2.0, span, m, 1, 128, False), base, [h], [p], h, p)
        aero = model.aero(1.0, 1j * k) / span
        errors.append(np.linalg.norm(aero - exact) / np.linalg.norm(exact))
        static = model.aero(1.0, 0.0) / span
        assert -static[0, 1] == pytest.approx(2 * np.pi, rel=0.005)
        assert 0.33 + 0.5 * static[1, 1] / static[0, 1] == pytest.approx(0.25, abs=1e-5)
        np.testing.assert_allclose(static[:, 0], 0.0, atol=1e-11)
    assert errors[-1] < 0.02 and min(np.array(errors[:-1]) / errors[1:]) > 1.9


def test_release_satisfies_uneliminated_flow_and_solid():
    wing = FiniteWing.goland(4, 8, 8)
    speed = 165.0
    data = wing.release(speed, 0.35)
    t = data["time_s"]
    g, p, f = wing.panels(data, np.arange(len(t)), speed, 0.05)
    grid = wing.grid
    dt = grid.dx / speed
    n = grid.n
    np.testing.assert_allclose(data["lift_N"], p.sum(axis=1) * grid.dx * grid.dy, atol=2.0e-11)
    np.testing.assert_allclose(data["shed_m2_s"], g[:, -n:], atol=2e-14)
    np.testing.assert_allclose(f, data["generalized_force"], atol=5e-11)
    # All previous TE rows enter the wake with their actual ages.
    A = grid.influence(0, grid.m + grid.steps)
    for i in [0, 1, 2, 9, 55]:
        rows = g[np.maximum(i - np.arange(1, grid.steps + 1), 0), -n:]
        rhs = speed * (wing.P @ data["q"][i]) + wing.V @ data["rate"][i]
        if i == 0:
            rhs += speed * np.deg2rad(0.05)
        np.testing.assert_allclose(A @ np.r_[g[i], rows.ravel()], rhs, atol=1e-12)
    # Check Newmark kinematics, both generalized equilibrium and work.
    q, v, a = (data[k] for k in ("q", "rate", "acceleration"))
    np.testing.assert_allclose(np.diff(q, axis=0), 0.5 * dt * (v[1:] + v[:-1]), atol=5e-17)
    np.testing.assert_allclose(np.diff(v, axis=0), 0.5 * dt * (a[1:] + a[:-1]), atol=5e-15)
    np.testing.assert_allclose(a @ wing.M.T + q @ wing.K.T + v @ wing.C.T, f, atol=2e-10)
    assert max(abs(data["energy_error_J"])) < 1e-10


def test_goland_root_and_growth(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / "cases/goland.json").read_text())
    result = execute(cfg, tmp_path / "fast")
    root = result["neutral"]
    assert root["speed_m_s"] == pytest.approx(169.0, rel=0.05)
    assert root["omega_rad_s"] == pytest.approx(69.0, rel=0.10)
    assert root["residual"] < 1e-8 and result["decay_to_growth_below_divergence"]
    assert result["max_energy_error_J"] < result["max_stored_energy_J"] * 1e-9
    with np.load(tmp_path / "fast" / "fields.npz") as a:
        assert a["lift_Pa"].shape == (cfg["snapshots"], np.prod(cfg["panels"]))
        assert a["cells"].shape[1] == 4
        assert abs(a["u"][:, a["points"][:, 1] == 0]).max() < 1e-14
    for u, name, sign in [(180.0, "fast", 1), (155.0, "slow", -1), ("neutral", "edge", 0)]:
        r = result if name == "fast" else execute(dict(cfg, speed_m_s=u), tmp_path / name)
        g = r["pole"]["growth_per_s"]
        for fit in r["tip_pitch_fits"].values():
            assert fit["growth_per_s"] == pytest.approx(g, abs=0.1)
            assert sign * fit["growth_per_s"] > 0 if sign else abs(fit["growth_per_s"]) < 0.001


def test_fe_mode_steady_and_free(tmp_path):
    wing = json.loads((Path(__file__).parents[1] / "cases/wing-springs.json").read_text())
    wing.update(shape=[6, 8, 4], modes=4)
    cfg = dict(
        kind="vortex",
        wing=wing,
        panels=[4, 8],
        wake_chords=15,
        mirror_root=False,
        speed_m_s="neutral",
        neutral_guess=[11, 65],
        duration_s=0.6,
        snapshots=9,
        incidence_deg=0.01,
    )
    r = execute(cfg, tmp_path / "spring")
    assert r["decay_to_growth_below_divergence"] and r["neutral"]["residual"] < 1e-10
    assert r["max_scaled_projection_error"] < 1e-10
    assert r["max_shed_error_m2_s"] < 1e-10
    with pytest.raises(ValueError, match="beam"):
        execute(dict(cfg, beam_modes=4), tmp_path / "error")
