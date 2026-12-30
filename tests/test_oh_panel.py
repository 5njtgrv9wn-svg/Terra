"""The signed ply axes, physical scale, constraints and unresolved experimental peaks."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import oh_panel as oh


def test_source_units_and_independent_bending_stiffness():
    law = oh.ply()
    assert law.density == pytest.approx(1560.286696)
    assert law.properties["E1"] == pytest.approx(22.14 * 6.894757293e9)
    assert law.properties["G23"] == pytest.approx(0.668 * 6.894757293e9)
    assert law.provenance("E3").url == oh.THESIS + "#page=67"
    panel = oh.PANELS["quasi"]
    scale = 1000 * oh.IN * oh.LBF
    # Oh section 3.3.2. Check each coefficient. The printed exponent on
    # lbf in disagrees with the SI stiffness scale from Table 4.1.
    restrained = oh.bending_stiffness(panel, restrained=True)
    np.testing.assert_allclose(
        restrained[np.triu_indices(3)] / scale,
        [1.867, 0.620, 0.081, 2.503, 0.029, 0.632],
        rtol=0,
        atol=0.0005,
    )
    released = oh.bending_stiffness(panel)
    assert 0 < released[1, 1] < restrained[1, 1]
    assert released[0, 1] / scale == pytest.approx(0.548534, abs=1e-6)


def test_layup_order_clamp_and_hammer_interpolation():
    panel = oh.PANELS["angle"]
    mesh, solid = oh.build(panel, 4, 6)
    axes = solid.orientations[:12, :, 0]
    angles = np.rad2deg(np.arctan2(axes[:, 1], axes[:, 0]))
    np.testing.assert_allclose(angles, [-75, 75, 75, -75, 75, -75, -75, 75, -75, 75, 75, -75])
    np.testing.assert_array_equal(solid.fixed.all(axis=1), mesh.points[:, 1] == 0)
    assert solid.mass == pytest.approx(0.280579852)
    site = oh._probes(mesh, mesh.points[None])[0] / oh.IN
    np.testing.assert_allclose(site[0, 4], [0.406, 8.013, 0.139 / 2])
    np.testing.assert_allclose(site[4, 6], [6.406, 11.213, 0.139 / 2])


@pytest.mark.parametrize("name", ["quasi", "angle"])
def test_all_twelve_plies_and_equivalent_parity_solves(name):
    panel = oh.PANELS[name]
    a = oh.solve(panel, *oh.GRIDS[0], branch="full")
    b = oh.split(panel, *oh.GRIDS[0])
    np.testing.assert_allclose(a.hz, b.hz, rtol=1e-6)
    np.testing.assert_allclose(a.normal_mass, b.normal_mass, rtol=0, atol=1e-7)
    assert np.min(oh.mac(a, b).diagonal()) > 0.99999
    assert a.hz[0] < a.hz[1]
    # The opposite tip corners move together in bending, oppositely in twist.
    s = b.probes[:2, :, -1, 2]
    np.testing.assert_array_equal(np.sign(s[:, 0] * s[:, -1]), [1, -1])
    data = json.loads((Path(__file__).parents[1] / "docs/studies/oh-panel.json").read_text())
    archive = data["panels"][name]
    np.testing.assert_allclose(a.hz, archive["grids"][0]["frequencies_Hz"], rtol=1e-6)
    assert [row["observed_Hz"] for row in archive["observations"]] == list(oh.OBSERVED_HZ[name])
    for row in archive["observations"]:
        j = row["computed_mode"]
        assert row["computed_Hz"] == archive["grids"][-1]["frequencies_Hz"][j - 1]
        z = np.array(archive["normalized_w_at_hammer_grid_by_mode"][str(j)])
        assert abs(z[0, 4]) == pytest.approx(row["laser_5Z_ratio"])
        assert np.max(abs(z)) == pytest.approx(row["largest_hammer_ratio"])
        if row["status"] == "ordered":
            expected = 100 * (row["computed_Hz"] / row["observed_Hz"] - 1)
            assert row["signed_error_pct"] == pytest.approx(expected)
    assert archive["score"] == oh._summary(archive["observations"])


def test_observed_peaks_follow_the_transverse_branch_even_after_a_mode_crossing():
    s = oh.split(oh.PANELS["quasi"], 5, 8)
    rows = oh.compare("quasi", s)
    assert rows[8]["computed_mode"] == 10 and rows[9]["computed_mode"] == 9
    assert rows[9]["observed_Hz"] is None
    assert rows[9]["laser_5Z_ratio"] < 0.001
    assert all("signed_error_pct" not in r for r in rows[9:])
    assert rows[10]["difference_in_reverse_order_pct"] == pytest.approx(
        100 * (s.hz[10] / 1733.9 - 1)
    )
    assert oh._summary(rows)["ordered_peaks"] == 9
