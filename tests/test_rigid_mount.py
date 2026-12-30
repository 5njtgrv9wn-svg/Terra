"""Two-coordinate apparatus, span integration, checkpoint and work tests."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute
from terra.loads import load_path
from terra.mount import Mount, MountedWing
from terra.response import analyze
from terra.viewer import model
from terra.wing import WingCase, build_wing


def _case(**changes):
    c = json.loads((Path(__file__).parents[1] / "cases" / "wing-springs.json").read_text())
    c.update(modes=0, shape=[20, 1, 2], material=None, section_only=True, zeta_first=0.0)
    c.update(changes)
    return c


def _build(**changes):
    c = _case(**changes)
    c.pop("kind")
    c = WingCase(**c)
    _, surface, solid = build_wing(c)
    return c, surface, MountedWing(c, solid, solid.modes(0), 0.0)


def test_support_inertia_conjugacy_and_separate_damping():
    c, s, d = _build()
    assert c.flow_options["shape"][1] == 1
    assert d.M.shape == (2, 2)
    x = s.wall(d.initial().u, d.initial().v)
    assert np.ptp(x.position[:, 1]) < 1e-12
    assert np.min(x.position[:, 1]) == pytest.approx(c.span_m / 2)
    fluid_mass = d.solid.volumes.sum() * c.rho_kg_m3
    assert d.effective_solid_mass_kg == pytest.approx(d.dry_mass_kg - fluid_mass)
    assert np.all(np.linalg.eigvalsh(d.dry_M - d.M) > 0)
    params = dict(c.mount)
    params.pop("damping")
    params.update(plunge_damping=0.03, pitch_damping=0.006)
    _, _, sharp = _build(mount=params, wall="sharp", displaced_mass=False)
    np.testing.assert_allclose(sharp.dry_M, d.dry_M)
    np.testing.assert_array_equal(sharp.M, d.dry_M)
    np.testing.assert_allclose(
        np.diag(sharp.C) / (2 * np.sqrt(np.diag(sharp.K) * np.diag(sharp.M))), [0.03, 0.006]
    )
    with pytest.raises(ValueError, match="damping"):
        Mount(**params, damping=0.01)
    with pytest.raises(ValueError, match="damping"):
        Mount(**dict(params, pitch_damping=None))
    with pytest.raises(ValueError, match="section_only"):
        _build(shape=[10, 2, 2])
    with pytest.raises(ValueError, match="rigid support"):
        _build(material="rohacell-31")


def test_element_effect_uses_same_linearized_modes():
    cfg = _case(modes=2, section_only=False, shape=[8, 10, 4], material="rohacell-31")
    del cfg["kind"], cfg["mount"]
    frequencies = []
    for changes in (dict(mechanics="finite"), dict(enhanced_strain=False), {}):
        c = WingCase(**dict(cfg, **changes))
        _, _, solid = build_wing(c)
        frequencies.append(solid.modes(2)[0])
    np.testing.assert_allclose(frequencies[0], frequencies[1], rtol=1e-9)
    assert frequencies[1][0] > frequencies[2][0]
    with pytest.raises(ValueError, match="enhanced_strain"):
        WingCase(**cfg, mechanics="finite", enhanced_strain=True)


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["diffuse", "sharp"])
def test_extensive_load_and_energy_scale_with_physical_span(tmp_path, wall):
    astra = pytest.importorskip("astra_les")
    if wall == "sharp" and not hasattr(astra.Flow, "trial_surface"):
        pytest.skip("ASTRA build predates the optional link boundary")
    cases = []
    for n in (1, 2):
        cfg = _case(
            steps=640,
            ramp_steps=180,
            checkpoint_every=0,
            threads=1,
            wall=wall,
            displaced_mass=wall == "diffuse",
            span_m=0.16 * n,
            snapshots=4,
        )
        p = tmp_path / str(n)
        score = execute(cfg, p)
        assert score["peak_tip_m"] > 1e-10 and "peak_stress_Pa" not in score
        assert "stress_Pa" not in (p / "last.vtu").read_text()
        assert model(p)["flow"]["span"] == cfg["span_m"]
        assert "links" in analyze(p) if wall == "sharp" else "peak_slip_rms_fraction" in analyze(p)
        with pytest.raises(ValueError, match="rigid"):
            load_path(p)
        cases.append(np.genfromtxt(p / "history.csv", names=True, delimiter=","))
    for field, factor in {
        "lift_N": 2,
        "ib_body_J": 2,
        "kinetic_J": 2,
        "pitch_deg": 1,
        "CL": 1,
    }.items():
        a, b = cases[0][field], cases[1][field]
        np.testing.assert_allclose(factor * a, b, rtol=1e-5, atol=np.max(abs(b)) * 1e-5)
