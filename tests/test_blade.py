"""Checks on the rotational strip, work transfer and Tian comparison."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from terra.blade import BladeCase, _geometry_check, compare, estimate_blade
from terra.blade_beam import (
    BUOYANCY,
    DENSITY,
    LENGTH,
    MASS,
    POISSON,
    REFERENCE_FORCE,
    SECOND_MOMENT,
    THICKNESS,
    WIDTH,
    YOUNG,
    BladeDynamics,
)
from terra.sharp import Skin
from tools.blade_dry import elastica, free_quarter, projected


def test_dimensions_and_elastica():
    d = BladeDynamics(0.0003125)
    np.testing.assert_allclose(np.ptp(d.solid.points, axis=0), [0.002, 0.01, 0.05])
    assert MASS == pytest.approx(0.000678)
    assert YOUNG == pytest.approx(487805.44)
    assert DENSITY == pytest.approx(678)
    assert REFERENCE_FORCE == pytest.approx(0.0064)
    assert BUOYANCY == pytest.approx(0.0031552)
    np.testing.assert_allclose(d.body_force(True).sum(axis=0), [0, 0, BUOYANCY])
    assert not d.body_force(False).any()
    plate = BladeDynamics(d.dt, bending="plate")
    assert plate.EI == pytest.approx(d.EI / (1 - POISSON**2))
    f1 = 1.875104068711961**2 * np.sqrt(d.EI / (MASS * LENGTH**3)) / (2 * np.pi)
    assert d.frequencies_Hz[0] == pytest.approx(f1, rel=4e-4)
    assert d.frequencies_Hz[0] < f1  # rotary inertia lowers the first frequency
    ref = elastica(YOUNG * SECOND_MOMENT)
    result = projected(6)
    for k in ("tip_x_m", "tip_z_m", "tip_rad"):
        assert result[k] == pytest.approx(ref[k], rel=5e-7)
    assert result["root_Nm"] == pytest.approx(ref["root_Nm"], rel=1e-3)


def test_free_release_second_order():
    results = [free_quarter(n) for n in (32, 64, 128)]
    angles = [row["angle_fraction"] for row in results]
    np.testing.assert_allclose(np.divide(angles[:-1], angles[1:]), 4, rtol=0.01)
    assert max(abs(row["relative_energy_error"]) for row in results) < 1.0e-9


def test_finite_bending_under_pure_end_couple():
    d = BladeDynamics(0.001)
    phi = 1.05
    moment = d.EI * phi / LENGTH
    force = np.zeros_like(d.solid.points)
    # Equal and opposite forces on the free end, tangent to the deformed centreline.
    line = np.array([np.sin(phi), 0, np.cos(phi)])
    force[d.solid.indices[0, :, -1]] = line * moment / (2 * THICKNESS)
    force[d.solid.indices[1, :, -1]] = -line * moment / (2 * THICKNESS)
    state = d.equilibrium(force)
    np.testing.assert_allclose(state.q, [phi, 0, 0, 0, 0, 0], atol=2e-9)
    np.testing.assert_allclose(state.u[d.solid.nodes("z-")], 0.0, atol=1e-16)
    mid = (d.solid.points + state.u).reshape(4, -1, 3).mean(axis=0)
    radius = LENGTH / phi
    np.testing.assert_allclose(mid[:, 0], radius * (1 - np.cos(phi * d.station)), atol=1e-12)
    np.testing.assert_allclose(mid[:, 2], radius * np.sin(phi * d.station) - LENGTH / 2, atol=1e-12)
    curv, energy = d.fields(state.q)
    np.testing.assert_allclose(curv, 1 / radius, rtol=1e-8)
    assert energy.sum() == pytest.approx(d.energy(state)[1], rel=1e-12)
    assert energy.sum() == pytest.approx(0.5 * phi * moment, rel=1e-10)


def test_wall_kinematics_work_and_sign():
    rng = np.random.default_rng(54)
    d = BladeDynamics(0.0003125)
    q = rng.normal(scale=0.15, size=d.order)
    v = rng.normal(scale=2.1, size=d.order)
    a = rng.normal(scale=7.6, size=d.order)
    s = d.kinematics(q, v, a)
    skin = Skin(d.solid)
    wall = skin.wall(s.u, s.v)
    loads = rng.normal(scale=0.001, size=wall.velocity.shape)
    nodal = skin.distribute(loads)
    generalized = d.generalized(q, nodal)
    assert np.sum(wall.velocity * loads) == pytest.approx(generalized @ v, abs=1e-16)
    eps = 1.0e-6

    def moved(t):
        return d.kinematics(q + t * v + 0.5 * t**2 * a, v + t * a, a)

    plus, minus = moved(eps), moved(-eps)
    np.testing.assert_allclose((plus.u - minus.u) / (2 * eps), s.v, atol=7e-12)
    np.testing.assert_allclose((plus.v - minus.v) / (2 * eps), s.a, atol=2e-10)
    assert np.sum((plus.u - minus.u) * nodal) / (2 * eps) == pytest.approx(
        generalized @ v, rel=1e-9
    )
    upward = d.body_force(True)
    zero = np.zeros(d.order)
    np.testing.assert_allclose(d.generalized(zero, upward), 0, atol=1e-21)
    # A rising load straightens a blade displaced downstream.
    zero[0] = 0.7
    assert d.generalized(zero, upward)[0] < 0


def test_reversible_trial_and_kinetic_energy_balance():
    d = BladeDynamics(0.0003125, segments=32)
    rng = np.random.default_rng(62)
    load = rng.normal(scale=0.00025, size=d.solid.points.shape)
    old = d.initial(load, q=rng.normal(scale=0.018, size=d.order), rate=np.arange(d.order))
    result = d.trial(old, load)
    d.trial(old, -load)
    assert result.residual_Nm < 1.0e-14
    np.testing.assert_array_equal(d.trial(old, load).u, result.u)
    np.testing.assert_allclose(result.q - old.q, 0.5 * d.dt * (old.rate + result.rate), atol=1e-14)
    np.testing.assert_allclose(
        result.rate - old.rate, 0.5 * d.dt * (old.alpha + result.alpha), atol=1e-14
    )
    # Dot the physical-time balance with a nonzero generalized rate.
    eps = 1.0e-8

    def e(t):
        return sum(
            d.energy(d.kinematics(old.q + t * old.rate, old.rate + t * old.alpha, old.alpha))
        )

    assert (e(eps) - e(-eps)) / (2 * eps) == pytest.approx(np.sum(load * old.v), rel=1e-7)


def test_exact_implicit_tangent():
    d = BladeDynamics(0.0003125)
    rng = np.random.default_rng(98)
    q = rng.normal(scale=0.16, size=d.order)
    velocity = rng.normal(scale=0.9, size=d.order)
    accel = rng.normal(scale=3.1, size=d.order)
    load = d._section_load(rng.normal(scale=0.001, size=d.solid.points.shape))
    direction = rng.normal(size=d.order)
    dq, dv, da = 0.12, 0.15, 0.92

    def evaluate(t):
        return d._balance(
            q + t * dq * direction,
            velocity + t * dv * direction,
            accel + t * da * direction,
            load,
            dq,
            dv,
            da,
        )

    eps = 1.0e-5
    measured = (evaluate(eps)[0] - evaluate(-eps)[0]) / (2 * eps)
    np.testing.assert_allclose(measured, evaluate(0)[1] @ direction, rtol=2e-9, atol=1.0e-14)


def config():
    return json.loads((Path(__file__).resolve().parents[1] / "cases" / "blade.json").read_text())


def test_matched_sensitivity_inputs():
    root = Path(__file__).resolve().parents[1] / "cases"
    base = dict(config(), geometry="predict-on-switch")
    for name, delta in (
        ("", {}),
        ("-plate", dict(bending="plate")),
        ("-fine", dict(cells_per_width=12, steps=18000, ramp_steps=1500)),
        ("-offset", dict(offset_dx=[0, 0, 0.25])),
        ("-reference", dict(box="reference")),
    ):
        case = json.loads((root / f"blade-switch{name}.json").read_text())
        assert case == dict(base, **delta)
        c = estimate_blade(case)
        assert c["duration_s"] == pytest.approx(3.75)
        assert c["width_transits"] == pytest.approx(60)
        assert case["ramp_steps"] * c["dt_s"] == pytest.approx(0.3125)


def test_case_and_geometry():
    c = BladeCase()
    assert estimate_blade(config())["shape"] == (97, 64, 88)
    assert c.dt == pytest.approx(0.0003125)
    assert c.flow_options["nu"] == pytest.approx(0.000016)
    assert c.targets == dict(CD=1.02, dx_over_b=2.34, drop_over_b=0.67)
    actual = replace(c, box="reference", reynolds=1600, buoyant=True)
    assert actual.flow_options["shape"] == (169, 128, 136)
    assert actual.targets["CD"] == 1.03
    assert actual.flow_options["nu"] == pytest.approx(1.0e-6)
    assert actual.flow_options["origin"][0] == pytest.approx(-5 * WIDTH)
    d = c.dynamics()
    check = _geometry_check(d.solid)
    check(d.initial().u)
    bad = np.zeros_like(d.solid.points)
    bad[d.solid.nodes("z+"), 2] = -LENGTH
    with pytest.raises(ValueError, match="monotone"):
        check(bad)
    bad = np.zeros_like(d.solid.points)
    bad[d.solid.nodes("x+"), 0] = -2 * THICKNESS
    with pytest.raises(ValueError, match="folded"):
        check(bad)


def test_no_early_comparison_or_stationarity_from_error():
    c = BladeCase()
    series = np.tile([0.9, 2.12, 0.64], (5000, 1))
    assert compare(c, series[:-1])["adjacent_means_stable"] is None
    off = compare(c, series)
    assert off["adjacent_means_stable"]
    assert off["relative_error"]["CD"] == pytest.approx(0.9 / 1.02 - 1.0)
    series[3000:] = list(c.targets.values())
    report = compare(c, series)
    assert not report["adjacent_means_stable"]
    assert report["relative_error"]["drop_over_b"] == pytest.approx(0, abs=1e-13)
    assert report["window_steps"] == 2000


@pytest.mark.parametrize(
    "params",
    [
        dict(buoyant=True),
        dict(reynolds=1000),
        dict(cells_per_width=1),
        dict(offset_dx=[0, 0.51, 0]),
        dict(segments=21),
        dict(bending="solid"),
        dict(steps=0),
        dict(ramp_steps=-1),
        dict(threads=True),
        dict(controls={"omega": 0.0}),
    ],
)
def test_invalid_cases(params):
    with pytest.raises(ValueError):
        BladeCase(**params)


@pytest.mark.astra
def test_real_lattice_small(tmp_path):
    pytest.importorskip("astra_les")
    from terra.cli import execute

    folder = tmp_path / "tiny"
    params = dict(config(), cells_per_width=4, ramp_steps=100, steps=12, snapshots=2)
    execute(params, folder)
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["max_ratio"] <= 1
    assert summary["comparison"]["adjacent_means_stable"] is None
    assert estimate_blade(params, folder)["projected_wall_s"] > 0
    with np.load(folder / "fields.npz") as frames:
        np.testing.assert_array_equal(frames["step"], [1, 12])
        assert frames["cells"].shape == (params["segments"], 8)
        assert frames["velocity_m_s"].shape == (2, 49, 44, 3)
        assert np.isfinite(frames["u"]).all()
