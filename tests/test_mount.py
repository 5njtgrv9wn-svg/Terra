"""Verify the mounted variational basis independently of the direct flow."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from terra.mount import MountedWing
from terra.study import screen
from terra.wing import WingCase, build_wing


def settings():
    params = json.loads(
        (Path(__file__).resolve().parents[1] / "cases" / "wing-springs.json").read_text()
    )
    params.pop("kind")
    params.update(shape=[6, 7, 2], modes=3)
    return params


def test_support_coordinates_and_virtual_work():
    c = WingCase(**settings())
    mesh, _, solid = build_wing(c)
    modes = solid.modes(c.modes)
    dyn = MountedWing(c, solid, modes, 2.0e-5)
    g = c.mount
    b = c.chord_m / 2.0
    x = (g["x_cg"] - g["x_ea"]) * 2
    np.testing.assert_allclose(
        dyn.dry_M[:2, :2] / (dyn.dry_mass_kg * b * b), [[1, x], [x, g["radius_b"] ** 2]], atol=2e-12
    )
    strips = dyn.strips(mesh, c.rho_kg_m3)
    # Zero plunge of the elastic axis in a pure rigid pitch.
    scale = 2 * np.pi * c.rho_kg_m3 * b**4 * c.span_m
    np.testing.assert_allclose(
        strips.B0[:2, :2] / scale, [[0.0, 1.0], [0.0, 0.5 - 2 * g["x_ea"]]], atol=1.0e-13
    )
    assert np.linalg.eigvalsh(strips.M - dyn.dry_M).min() > -1.0e-11
    assert np.all(dyn.frequencies > 0)
    # Pitch and translation carry no strain.
    for shape in dyn.phi[:2]:
        assert abs(solid.fields(shape).energy.sum()) < 1e-18
    state = dyn.initial()
    f = np.zeros_like(mesh.points)
    old = f.copy()
    work = 0.0
    for i in range(100):
        f[mesh.nodes("tip"), 2] = 0.001 * np.sin(i / 7)
        new = dyn.trial(state, f)
        work += 0.5 * np.sum((old + f) * (new.u - state.u)) - dyn.dissipation(state, new)
        assert sum(dyn.energy(new)) == pytest.approx(work, rel=1e-9, abs=1.0e-17)
        expected = np.einsum("ijk,jk->i", dyn.phi, f)
        np.testing.assert_allclose(
            dyn.M @ new.qa + dyn.C @ new.qv + dyn.K @ new.q, expected, atol=2.0e-12
        )
        state, old = new, f.copy()
    with pytest.raises(ValueError, match="ballast"):
        MountedWing(replace(c, mount=dict(g, mass_ratio=0.1)), solid, modes, 2.0e-5)
    with pytest.raises(ValueError, match="incidence"):
        MountedWing(replace(c, alpha_deg=2.0), solid, modes, 2.0e-5)


def test_screen_records_units_and_dry_modes():
    result = screen({"kind": "wing", **settings()}, 2.0, 18.0, 30)
    assert len(result["dry_frequencies_Hz"]) == 5
    assert len(result["sweep_m_s"]) == len(result["frequency_Hz"]) == 30
    assert np.isfinite(result["rightmost_oscillatory_growth_per_s"]).all()
    np.testing.assert_array_equal(
        result["below_divergence"], result["sweep_m_s"] < result["divergence_m_s"]
    )


def test_clamped_zero_incidence_screen_with_actual_material_mass():
    cfg = settings()
    cfg.pop("mount")
    cfg.update(alpha_deg=5.0)
    result = screen({"kind": "wing", **cfg}, 2.0, 20.0, 10)
    zero = WingCase(**dict(cfg, alpha_deg=0.0, displaced_mass=False))
    _, _, model = build_wing(zero)
    assert result["incidence_deg"] == 0.0
    assert result["support"] == "clamped"
    assert result["dry_mass_kg"] == pytest.approx(model.mass)
