"""Rigid, end-to-end 2-D control and its normalization."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.fixed import fixed_case
from terra.study import estimate
from terra.wing import wetted_surface


def case():
    return json.loads((Path(__file__).parents[1] / "cases" / "section.json").read_text())


def test_periodic_section_keeps_only_wetted_edges():
    cfg = case()
    assert estimate(cfg)["shape"] == (145, 1, 80)
    cfg.pop("kind")
    c = fixed_case(cfg)
    mesh = c.structural_geometry
    assert c.span_m == c.dx
    assert len(mesh.cells) == 96 * 4
    assert set(mesh.patches) == {"nose", "trailing", "upper", "lower"}
    skin = wetted_surface(mesh, c.dx)
    np.testing.assert_allclose(skin.pressure(10).sum(axis=0), 0, atol=1e-16)
    np.testing.assert_allclose(skin.reference[:, 1], c.dx / 2, atol=1e-16)
    with pytest.raises(ValueError, match="one span cell"):
        fixed_case(dict(cfg, span_m=0.2))
    with pytest.raises(ValueError, match="one span cell"):
        fixed_case(dict(cfg, shape=[96, 12, 4]))


@pytest.mark.astra
def test_symmetric_zero_incidence_section(tmp_path):
    pytest.importorskip("astra_les")
    from terra.cli import execute

    cfg = dict(case(), alpha_deg=0.0, threads=1, steps=240, ramp_steps=160, snapshots=3)
    summary = execute(cfg, tmp_path / "section")
    assert summary["mean_CD"] > 0
    assert abs(summary["mean_CL"]) < 1e-10
    h = np.genfromtxt(tmp_path / "section" / "history.csv", delimiter=",", names=True)
    area = cfg["chord_m"] ** 2 / cfg["cells_per_chord"]
    dynamic = 0.5 * cfg["rho_kg_m3"] * cfg["speed_m_s"] ** 2
    np.testing.assert_allclose(h["drag_N"], dynamic * area * h["CD"])
    assert summary["previous_std_CD"] == pytest.approx(h["CD"][120:180].std())
    assert summary["std_CD"] == pytest.approx(h["CD"][180:].std())
    from terra.viewer import model

    section = model(tmp_path / "section")
    assert section["flow"]["span"] == pytest.approx(cfg["chord_m"] / cfg["cells_per_chord"])
    assert section["flow"]["blend"] == pytest.approx(0.5)
