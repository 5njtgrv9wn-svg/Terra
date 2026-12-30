"""Independent force, beam, elasticity and mesh checks for tools.taper_check."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from terra.layup import clamped_wing
from terra.materials import get_material
from tools.taper_check import (
    _moment_force,
    _optimize,
    beam,
    continuous_bound,
    measure,
    moment,
    section,
    tip_force,
    wing,
)


@pytest.mark.parametrize("tip_scale", [1.0, 0.72])
def test_polygon_and_tip_load_against_quad_surface_integration(tip_scale):
    c = wing((7, 4, 3), cosine=0.37, section_thickness_scale=(1.0, 1.2, 0.9, 1.1, tip_scale))
    s = section(c)
    mesh = c.structural_geometry
    x = (1.0 + np.array([-1.0, 1.0]) / np.sqrt(3)) / 2
    rule = [(i, a, b, 0.25) for i in range(len(mesh.patches["tip"])) for a in x for b in x]
    surface = mesh.surface("tip", quadrature=rule)
    area = surface.area.sum()
    z = surface.reference[:, 2]
    assert area == pytest.approx(tip_scale * s.area, rel=1e-13, abs=0)
    assert surface.area @ (z * z) == pytest.approx(tip_scale**3 * s.inertia, rel=1e-13, abs=0)
    f = tip_force(mesh, s)
    np.testing.assert_allclose(
        f, surface.pressure(0, shear=np.tile([0, 0, 1 / area], (len(z), 1))), atol=1e-15
    )
    np.testing.assert_allclose(f.sum(axis=0), [0, 0, 1], atol=1e-15)
    centroid = np.array([s.centroid, c.span_m, 0.0])
    np.testing.assert_allclose(np.cross(mesh.points - centroid, f).sum(axis=0), 0.0, atol=1e-15)
    if tip_scale == 1.0:
        t = _moment_force(mesh, s, 3.0)
        np.testing.assert_allclose(t, surface.pressure(3 * z), rtol=1e-13, atol=1e-19)
        np.testing.assert_allclose(t.sum(axis=0), 0.0, atol=1e-19)
        torque = np.cross(mesh.points - centroid, t).sum(axis=0)
        np.testing.assert_allclose(torque, [3 * s.inertia, 0, 0], atol=1e-19, rtol=1e-13)


def test_uniform_cantilever_exact_fundamental_shape_and_frequency():
    c = wing()
    s = section(c)
    a = get_material(c.material)
    ref = beam(c, np.ones(9))
    b = 1.875104068711961
    q = np.linspace(0, b, c.shape[1] + 1)
    ratio = (np.cosh(b) + np.cos(b)) / (np.sinh(b) + np.sin(b))
    w = np.cosh(q) - np.cos(q) - ratio * (np.sinh(q) - np.sin(q))
    freq = b**2 * np.sqrt(a.E * s.inertia / (a.density * s.area)) / (2 * np.pi * c.span_m**2)
    assert ref["tip_m"] == pytest.approx(c.span_m**3 / (3 * a.E * s.inertia), rel=1e-13)
    assert ref["frequency_Hz"] == pytest.approx(freq, rel=1e-12)
    np.testing.assert_allclose(ref["mode"], w / w[-1], atol=2e-12, rtol=0)


def test_linear_taper_exact_integral_and_beam_sensitivity():
    c = wing()
    s = np.linspace(2 / 3, 4 / 3, 6)
    f = 0.3
    ref = beam(c, s, force_N=f)
    # Integral of (1-q)^2/(1+q)^3 from 0 to 1 equals log(2)-1/2.
    ratio = 3 * (3 / 2) ** 3 * (np.log(2) - 0.5)
    uniform = beam(c, np.ones(6), force_N=f)
    assert ref["tip_m"] / uniform["tip_m"] == pytest.approx(ratio, rel=1e-12)
    assert ref["mass_kg"] == pytest.approx(uniform["mass_kg"], rel=1e-13)
    h = 1e-5

    def tip(y):
        return beam(c, y, force_N=f)["tip_m"]

    for g, d in zip(ref["gradient_J"], np.eye(len(s))):
        assert g == pytest.approx(
            f * (tip(s + h * d) - tip(s - h * d)) / (2 * h), rel=2e-7, abs=1e-14
        )


def test_continuous_bound_by_direct_integration():
    r = continuous_bound()
    k = r["scale_factor"]

    def s(x):
        return np.clip(k * np.sqrt(x), 0.7, 1.3)

    points = [(0.7 / k) ** 2, (1.3 / k) ** 2]
    assert quad(s, 0, 1, points=points)[0] == pytest.approx(1.0, abs=1e-12)
    j = quad(lambda x: 3 * x**2 / s(x) ** 3, 0, 1, points=points)[0]
    assert j == pytest.approx(r["compliance_fraction"], abs=1e-12)


def test_exact_pure_moment_control_and_interpolation_energy():
    c = wing()
    a = moment(c)
    b = moment(replace(c, shape=(8, 16, 2)))
    ordinary = moment(replace(c, enhanced_strain=False))
    assert a["extra_energy_fraction"] == pytest.approx(4 * b["extra_energy_fraction"], rel=1e-10)
    assert (
        0
        < b["extra_energy_fraction"]
        < a["extra_energy_fraction"]
        < ordinary["extra_energy_fraction"]
    )
    for row in (a, b, ordinary):
        r = row["predicted_extra_energy_fraction"]
        assert row["extra_energy_fraction"] == pytest.approx(r, rel=1e-10)
        # The exact nodal samples are an admissible trial vector.
        assert 1 / (1 + r) - 1e-8 <= row["moment_compliance_relative_error"] + 1 < 1
    with pytest.raises(ArithmeticError, match="interpolated field"):
        moment(c, centered=True)


def test_banded_solution_against_standard_static_and_modal_solves():
    c = wing((6, 8, 2), span_m=0.28)
    s = np.array([1.2, 1.1, 1.0, 0.95, 0.70])
    result = measure(c, s, force_N=0.25)
    scales = np.interp(np.linspace(0, 4, 9), np.arange(5), s)
    full = replace(c, section_thickness_scale=scales.tolist())
    mesh = full.structural_geometry
    solid = clamped_wing(full, mesh)
    f = tip_force(mesh, section(full))
    assert result["tip_m"] == pytest.approx(np.sum(f * solid.static(0.25 * f)), rel=1e-7)
    assert result["frequency_Hz"] == pytest.approx(solid.modes(1)[0][0], rel=1e-7)
    assert result["mean_section_MAC"] > 0.999


def test_two_frozen_steps_help_on_a_refined_grid():
    c = wing()
    history = _optimize(c, 2)["history"]
    refined = replace(c, shape=(8, 16, 2))
    u = measure(refined, np.ones(9))
    v = measure(refined, history[-1]["scales"])
    assert v["mass_kg"] == pytest.approx(u["mass_kg"], rel=1e-12)
    assert v["tip_m"] < u["tip_m"] and v["frequency_Hz"] > u["frequency_Hz"]
    with pytest.raises(ValueError, match="knots"):
        measure(replace(c, shape=(8, 12, 2)), history[-1]["scales"])
    with pytest.raises(ValueError, match="positive thickness"):
        beam(c, [1.0, 0.0])


def test_saved_history_and_refined_ranking():
    path = Path(__file__).parents[1] / "docs/studies/taper-check.json"
    report = json.loads(path.read_text())["slender"]
    history = report["optimization"]["history"]
    best = min(history, key=lambda r: r["beam_fraction"])
    final = history[-1]
    assert best["cycle"] == report["optimization"]["lowest_beam_cycle"]
    assert best["solid_fraction"] > final["solid_fraction"]
    grid = report["span_refinement"][-1]
    assert report["lowest_beam_cycle_on_fine_grid"]["tip_m"] < grid["design"]["tip_m"]
    for row in (best, final):
        s = row["scales"]
        assert np.mean((np.array(s[1:]) + s[:-1]) / 2) == pytest.approx(1.0, abs=1e-12)
        independent = beam(wing(), s)["tip_m"] / report["uniform"]["tip_m"]
        assert independent == pytest.approx(row["beam_fraction"], rel=1e-12)
