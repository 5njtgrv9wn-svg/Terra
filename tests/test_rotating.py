"""Independent kinematic, virtual-work and dynamic checks for a moving support."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.mount import MountedWing
from terra.rotating import RotatingWing
from terra.wing import WingCase, _markers, build_wing


def case(**options):
    c = json.loads((Path(__file__).parents[1] / "cases" / "wing-springs.json").read_text())
    c.pop("kind")
    c.update(
        support_motion="rotating",
        shape=[6, 8, 4],
        modes=4,
        threads=1,
        cells_per_chord=8,
        steps=180,
        ramp_steps=20,
        snapshots=4,
        checkpoint_every=90,
    )
    c.update(options)
    return c


def build(**options):
    c = WingCase(**case(**options))
    mesh, _, solid = build_wing(c)
    return c, mesh, RotatingWing(c, solid, solid.modes(c.modes), 1e-5)


def test_mount_required():
    with pytest.raises(ValueError, match="spring mount"):
        WingCase(**case(mount=None))


@pytest.mark.parametrize("displaced", [False, True])
def test_nodal_derivatives_and_virtual_power(displaced):
    c, _, dyn = build(displaced_mass=displaced)
    rng = np.random.default_rng(43)
    q = np.r_[0.2, 0.7, 1e-6 * rng.standard_normal(c.modes)]
    v = np.r_[0.4, 1.7, 1e-3 * rng.standard_normal(c.modes)]
    a = np.r_[1.0, -0.8, 0.1 * rng.standard_normal(c.modes)]
    mass, g = dyn.operators(q, v)
    np.testing.assert_allclose(mass, mass.T, atol=1e-16)
    zero = q * 0
    np.testing.assert_allclose(dyn.operators(zero, zero)[0], dyn.M, atol=1e-14)
    np.testing.assert_array_equal(dyn.operators(q, zero)[1], zero)
    state = dyn._state(q, v, a)
    f = rng.standard_normal(state.u.shape)
    assert dyn.generalized_load(state, f) @ v == pytest.approx(np.sum(state.v * f), rel=1e-12)
    h = 1e-5
    steps = [dyn._state(q + t * v + 0.5 * t**2 * a, v + t * a, a) for t in [-h, h]]
    before, after = steps
    np.testing.assert_allclose((after.u - before.u) / (2 * h), state.v, atol=3e-9)
    np.testing.assert_allclose((after.v - before.v) / (2 * h), state.a, atol=3e-8)
    mdot = (dyn.configuration(after.q)[1] - dyn.configuration(before.q)[1]) / (2 * h)
    assert v @ g == pytest.approx(0.5 * v @ mdot @ v, rel=1e-8)
    # Assemble inertia from actual Cartesian accelerations at the nodes.
    jac = np.array([dyn._state(q, d, zero).v.ravel() for d in np.eye(len(q))])
    direct = jac @ (dyn.solid.M @ state.a.ravel())
    ballast = dyn.support.copy()
    ballast[0, 1] *= np.cos(q[1])
    ballast[1, 0] *= np.cos(q[1])
    direct[:2] += ballast @ a[:2]
    direct[0] -= np.sin(q[1]) * dyn.support[0, 1] * v[1] ** 2
    np.testing.assert_allclose(mass @ a + g, direct, rtol=1e-11, atol=1e-14)
    # Start very close to the undeformed configuration.
    reference = MountedWing(c, dyn.solid, (dyn.solid.modes(c.modes)[0], dyn.phi[2:]), 1e-5)
    weak = 1e-9 * f
    actual = dyn.trial(dyn.initial(), weak)
    expected = reference.trial(reference.initial(), weak)
    np.testing.assert_allclose(actual.v, expected.v, rtol=1e-8, atol=1e-19)


def test_rigid_geometry_and_generalized_inertia():
    c, mesh, d = build(modes=0, material=None, zeta_first=0, displaced_mass=False)
    q = np.array([-0.42, 0.76])
    v = np.array([1.8, 5.2])
    state = d._state(q, v, np.zeros(2))
    assert np.max(abs(d.elastic(state))) == 0
    m = d.mount
    moment = d.dry_mass_kg * d.b**2
    ecc = 2 * (m.x_cg - m.x_ea)
    mass, g = d.operators(q, v)
    x = ecc * np.cos(q[1])
    np.testing.assert_allclose(mass / moment, [[1, x], [x, m.radius_b**2]])
    np.testing.assert_allclose(g / moment, [-ecc * np.sin(q[1]) * v[1] ** 2, 0])
    xyz = mesh.points + state.u
    axis = [c.chord_m * m.x_ea, 0, -q[0] * d.b]
    initial_arm = mesh.points - [axis[0], 0, 0]
    np.testing.assert_allclose(
        np.linalg.norm(xyz - axis, axis=1), np.linalg.norm(initial_arm, axis=1)
    )
    force = np.random.default_rng(52).standard_normal(xyz.shape)
    expected = np.cross(xyz - axis, force).sum(axis=0)[1]
    assert d.generalized_load(state, force)[1] == pytest.approx(expected)
    tip = _markers(c, mesh)
    assert tip(state.u)[1] == pytest.approx(np.rad2deg(q[1]))


def test_dry_energy_converges_quadratically():
    _, _, dyn = build(modes=0, material=None, zeta_first=0, displaced_mass=False)
    dyn.C.fill(0)
    q, v = np.array([0.15, 0.65]), np.array([-1.7, 4.5])
    mass, g = dyn.operators(q, v)
    initial = dyn._state(q, v, np.linalg.solve(mass, -g - dyn.K @ q))
    e0 = sum(dyn.energy(initial))

    def error(n):
        state = initial
        dyn.dt = 0.1 / n
        peak = 0
        for _ in range(n):
            state = dyn.trial(state, np.zeros_like(state.u))
            peak = max(peak, abs(sum(dyn.energy(state)) / e0 - 1))
        return peak

    coarse, fine = error(100), error(200)
    assert 3.7 < coarse / fine < 4.3
    assert fine < 1e-4


@pytest.mark.astra
@pytest.mark.parametrize("rigid", [False, True])
def test_coupled_motion_and_restart(tmp_path, rigid):
    pytest.importorskip("astra_les")
    from terra.cli import execute
    from terra.response import analyze

    cfg = case(**(dict(modes=0, material=None, zeta_first=0) if rigid else {}))
    cfg.update(kind="wing", gust_amplitude_m_s=0.8)
    full = tmp_path / "full"
    execute(cfg, full)
    execute(dict(cfg, steps=90), tmp_path / "first")
    source = tmp_path / "first" / "restart"
    execute(cfg, tmp_path / "rest", restart=source)
    with pytest.raises(ValueError):
        execute(dict(cfg, support_motion="linear"), tmp_path / "wrong", restart=source)
    a = np.genfromtxt(full / "history.csv", delimiter=",", names=True)
    b = np.genfromtxt(tmp_path / "rest" / "history.csv", delimiter=",", names=True)
    for name in a.dtype.names:
        if name != "energy_error_J":
            np.testing.assert_allclose(a[name][-90:], b[name], rtol=1e-10, atol=3e-15)
    assert abs(a["pitch_deg"]).max() > 1e-7
    diag = analyze(full, after=0)
    assert diag["fluid_work_J"] == pytest.approx(
        sum(diag["work_by_coordinate_J"].values()) + diag["work_quadrature_gap_J"],
        rel=1e-13,
        abs=1e-19,
    )
    with np.load(full / "fields.npz") as result:
        if rigid:
            assert "peak_von_mises" not in result and "u_elastic" not in result
            np.testing.assert_allclose(a["elastic_twist_deg"], 0, atol=1e-12)
        else:
            assert "body_stress_Pa" in (full / "last.vtu").read_text()
            assert np.linalg.norm(result["u_elastic"][-1] - result["u"][-1]) > 1e-10
            cell_energy = result["energy_density"][-1] @ result["volume"]
            assert 0 < cell_energy < a["elastic_J"][-1]
            from terra.ply import report

            assert report(full)["elastic_J"] == pytest.approx(cell_energy, rel=1e-10)
