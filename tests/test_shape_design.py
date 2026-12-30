"""Reanalysis of an incident, nonuniform, laminated wing with a sealed pocket."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from terra.layup import clamped_wing
from terra.pockets import carve
from terra.shape_design import _project, step, validate
from terra.wing import WingCase


def wing(**kwargs):
    c = json.loads((Path(__file__).parents[1] / "cases/wing-small.json").read_text())
    c.pop("kind")
    c.update(shape=(4, 5, 3), alpha_deg=8.0, cosine=0.5)
    return WingCase(**dict(c, **kwargs))


def sandwich(enhanced):
    return wing(
        shape=(6, 5, 4),
        enhanced_strain=enhanced,
        wall="sharp",
        displaced_mass=False,
        material=[
            {"material": "t300-weave", "angle_deg": 24.0},
            {"material": "nomex-eca-r-48", "angle_deg": -30.0},
            {"material": "glass-epoxy", "angle_deg": 43.0},
            {"material": "im7-8552", "angle_deg": 68.0},
        ],
        pockets=[
            dict(
                name="air",
                cells=[[1, 1, 1], [4, 4, 3]],
                rho_kg_m3=1.2,
                sound_m_s=343,
                initial_Pa=60,
            )
        ],
        section_thickness_scale=[1.04, 0.93, 1.09, 1.08, 0.91, 0.995],
    )


def loads(case):
    mesh = carve(case, case.structural_geometry)
    f = np.zeros((3, *mesh.points.shape))
    i = mesh.nodes("tip")
    f[0, i, 2] = 1 / len(i)
    f[1, i, 1] = 0.1 / len(i)
    f[2, i, 2] = np.sign(mesh.points[i, 0] - 0.04) / len(i)
    return f


def statics(case, s, forces):
    c = replace(case, section_thickness_scale=list(s))
    mesh = carve(c, c.structural_geometry)
    solid = clamped_wing(c, mesh)
    observed = [np.sum(f * solid.static(f)) for f in forces]
    return solid.mass, np.mean(observed)


@pytest.mark.parametrize("enhanced", [False, True])
def test_exact_gradient_against_stationwise_reanalysis(enhanced):
    c = sandwich(enhanced)
    f = loads(c)
    assert f.shape[1] < len(c.structural_geometry.points)
    f[:, 10:13] += np.random.default_rng(333).normal(size=(3, 3, 3)) * 0.05
    result = step(c, f)
    json.dumps(result, allow_nan=False)
    s = np.array(c.section_thickness_scale)
    dm = np.array(result["mass_gradient_kg"])
    g = np.array(result["gradient_J"])
    assert result["before"] == s.tolist() and result["status"] == "improved"
    h = 5e-4
    fd = []
    for e in np.eye(len(s)):
        # Fresh, fully assembled solves. All nodal forces retain their
        # global components, including at the changed moment arms.
        high = statics(c, s + h * e, f)
        low = statics(c, s - h * e, f)
        fd.append(np.subtract(high, low) / (2 * h))
    np.testing.assert_allclose(dm, np.array(fd)[:, 0], atol=0, rtol=1e-8)
    np.testing.assert_allclose(g, np.array(fd)[:, 1], atol=2e-6 * np.max(abs(g)), rtol=5e-6)
    # An unrelated scale vector verifies global affinity, including the void.
    q = np.linspace(0.79, 1.23, len(s))
    assert dm @ q == pytest.approx(statics(c, q, f)[0], rel=1e-12)
    assert result["mass_after_kg"] == pytest.approx(result["mass_before_kg"], rel=1e-12)
    stations = result["stations"]
    for when in ("before", "after"):
        mass, cost = statics(c, result[when], f)
        assert mass == pytest.approx(result[f"mass_{when}_kg"], rel=1e-12)
        assert cost == pytest.approx(result[f"compliance_{when}_J"], rel=1e-11)
        assert sum(r[f"mass_{when}_kg"] for r in stations) == pytest.approx(mass)
        assert sum(r[f"energy_{when}_J"] for r in stations) == pytest.approx(cost / 2, rel=1e-6)
    assert result["predicted_change_J"] < 0
    assert result["relative_improvement"] > 0
    assert result["redistributed_kg"] == pytest.approx(
        sum(max(0, r["mass_change_kg"]) for r in stations)
    )


def test_active_jump_fixed_stations_and_dry_mass():
    c = wing()
    f = loads(c)
    settings = dict(lower=0.92, upper=1.13, move=0.08, max_jump=0.02, fixed=[0, 5])
    r = step(c, f, **settings)
    assert r["status"] == "improved"
    after = np.array(r["after"])
    assert after[0] == after[-1] == 1
    assert after[1] > 1 and after[-2] < 1
    assert max(abs(np.diff(after))) == pytest.approx(0.02, abs=2e-14)
    assert validate(replace(c, section_thickness_scale=r["after"]), **settings) is None
    assert r["mass_before_kg"] == pytest.approx(r["mass_after_kg"], rel=1e-12)
    assert c.displaced_mass and c.section_thickness_scale is None
    raw = step(replace(c, displaced_mass=False), f, **settings)
    assert raw == r


def test_actual_compliance_can_reject_a_descent_direction_at_full_size():
    c = wing()
    result = step(c, loads(c), move=1.5, lower=0.08, upper=3.5, max_jump=None)
    assert result["status"] == "improved"
    assert result["trials"][0]["compliance_J"] > result["compliance_before_J"]
    assert result["line_search_factor"] == 0.5
    assert result["compliance_after_J"] < result["compliance_before_J"]
    for trial in result["trials"]:
        assert trial["mass_kg"] == pytest.approx(result["mass_before_kg"], rel=1e-12)


def test_no_drive_and_no_feasible_exchange_are_noops():
    c = wing()
    f = loads(c)
    supported = np.zeros_like(f)
    supported[:, c.structural_geometry.nodes("root"), 0] = 1.0
    for options, data in [
        ({}, supported),
        ({}, 0 * f),
        ({"max_jump": 0}, f),
        ({"fixed": list(range(5))}, f),
    ]:
        r = step(c, data, **options)
        assert r["status"] == "stationary" and r["before"] == r["after"]
        assert r["relative_improvement"] == r["redistributed_kg"] == 0
        assert not r["trials"]


def test_gradient_of_mean_is_unchanged_across_batch_boundaries():
    c = wing()
    f = loads(c)
    a = step(c, f)
    b = step(c, np.tile(f, (9, 1, 1)))
    np.testing.assert_allclose(a["gradient_J"], b["gradient_J"], rtol=1e-10)
    np.testing.assert_allclose(a["after"], b["after"], atol=2e-14, rtol=0)


def test_projection_clips_endpoints_and_respects_unequal_mass():
    # Target [0.2, 0, -0.2], repeated jump bound .04. Exact projected
    # solution follows by antisymmetry and the active jump constraints.
    dm = np.array([1.0, 2.0, 1.0])
    g = np.array([-1.0, 0.0, 1.0])
    d, _ = _project(np.ones(3), dm, g, np.zeros(3, bool), 0.7, 1.3, 0.2, 0.04)
    np.testing.assert_allclose(d, [0.04, 0, -0.04], atol=2e-14)
    d, _ = _project(np.ones(3), dm, g, np.zeros(3, bool), 0.95, 1.3, 0.2, None)
    np.testing.assert_allclose(d, [0.15, -0.05, -0.05], atol=2e-14)


def test_projection_with_a_long_chain_of_active_jump_bounds():
    # For this antisymmetric linear target, the constrained solution is
    # the steepest allowable linear ramp. Every jump is active.
    n = 64
    g = np.linspace(-1.0, 1.0, n)
    d, _ = _project(np.ones(n), np.ones(n), g, np.zeros(n, bool), 0.7, 1.3, 0.1, 0.001)
    np.testing.assert_allclose(d, np.linspace(0.0315, -0.0315, n), atol=3e-13, rtol=0)
    assert abs(d.sum()) < 1e-12


@pytest.mark.parametrize(
    "bad",
    [
        dict(move=True),
        dict(move=0),
        dict(upper=np.nan),
        dict(upper=10**400),
        dict(lower=0),
        dict(lower=1.05),
        dict(upper=9),
        dict(max_jump=-0.1),
        dict(max_jump=False),
        dict(fixed=[1, 1]),
        dict(fixed=[6]),
        dict(fixed=[-1]),
        dict(fixed=[0.0]),
        dict(fixed=[True]),
        dict(fixed=1),
    ],
)
def test_bad_controls_are_rejected_before_a_run(bad):
    with pytest.raises(ValueError):
        validate(wing(), **bad)


def test_reject_other_models_bad_station_jumps_and_malformed_loads():
    for c in (wing(mechanics="finite"), wing(mount={}), None):
        with pytest.raises(ValueError, match="clamped"):
            validate(c)
    with pytest.raises(ValueError, match="max_jump"):
        validate(wing(section_thickness_scale=[1, 1, 0.90, 1.24, 1, 1]))
    c = sandwich(True)
    f = loads(c)
    for bad in (
        f[0],
        f[:0],
        f[:, :, :2],
        f.astype(bool),
        f * np.nan,
        np.zeros((1, *c.structural_geometry.points.shape)),
    ):
        with pytest.raises(ValueError, match="loads"):
            step(c, bad)
