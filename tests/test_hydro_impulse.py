"""Geometry and two-stage sharp pressure impulse checks."""

import numpy as np
import pytest

from tools.hydro_impulse import compare_counts, evaluate, geometry, study


@pytest.mark.parametrize(
    "name,sites,links,solid",
    [
        ("moving-8", 610, 2416, 170),
        ("moving", 2406, 9744, 1490),
        ("moving-24", 5368, 22396, 4982),
        ("moving-24-minus", 5372, 22406, 5070),
        ("moving-24-plus", 5206, 22038, 4738),
        ("moving-24-skin", 5388, 22426, 5092),
    ],
)
def test_counts_match_original_uncropped_foil(name, sites, links, solid):
    row = study(name)
    assert (row["sites"], row["links"], row["solid_sites"]) == (sites, links, solid)
    assert row["fallback_links"] == 0 and 0 < row["short_donor"] < row["links"]
    assert "native_max_errors" not in row


def test_pressure_gain_mirror_and_integer_grid_shift():
    points, triangles, cfg = geometry("moving-8")
    ref, _ = evaluate(points, triangles, cfg)
    dx = cfg["dx"]
    cfg["origin"] = np.asarray(cfg["origin"]) + np.array([1, -1, 1]) * dx
    shift, _ = evaluate(points, triangles, cfg)
    compare_counts(ref, shift)
    np.testing.assert_allclose(shift["CD_CL_CMy_per_Cp"], ref["CD_CL_CMy_per_Cp"], atol=1e-12)
    cfg["origin"][2] = -cfg["origin"][2] - (cfg["shape"][2] - 1) * dx
    reflected, _ = evaluate(points * [1, 1, -1], triangles[:, ::-1], cfg)
    compare_counts(ref, reflected)
    np.testing.assert_allclose(
        reflected["CD_CL_CMy_per_Cp"], np.asarray(ref["CD_CL_CMy_per_Cp"]) * [1, -1, -1], atol=1e-12
    )
    with pytest.raises(ValueError, match="sites"):
        compare_counts(ref, dict(reflected, sites=0))


@pytest.mark.astra
def test_two_steps_at_rest():
    astra = pytest.importorskip("astra_les")
    if not hasattr(astra.Flow, "trial_surface"):
        pytest.skip("requires ASTRA sharp surfaces")
    row = study("moving-8", check_astra=True)
    assert row["native_max_errors"]["gain"] < 1e-8
