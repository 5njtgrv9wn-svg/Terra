"""Check benchmark transcription and numerical integrity, without fitting data."""

import numpy as np
from numpy.testing import assert_allclose

from terra.solid_agard import LEVELS, MEASURED_HZ, model, study


def test_agard_geometry_and_clamp():
    s = model((10, 12, 1))
    x = s.points.reshape(11, 13, 2, 3) / 0.0254
    # Table 2, joints 3, 9, 121. Table 1 has a small finite trailing edge.
    assert_allclose(x[2, 0, 0, :2], (4.392, 0.0))
    assert_allclose(x[8, 0, 0, :2], (17.568, 0.0))
    assert_allclose(x[-1, -1, 1], (46.362, 30.0, 0.00009 * 14.496))
    assert_allclose(x[4, 0, 1, 2], 21.960 * 0.01997)
    assert s.fixed.sum() == 7 * 2 * 3
    assert_allclose(s.orientations[0, :, 0], (np.sqrt(0.5), np.sqrt(0.5), 0.0))
    assert_allclose(s.mass, s.volumes.sum() * 381.98)


def test_agard_reproducible_comparison_and_mode_tracking():
    results = study(LEVELS[:2])
    first, last = results["meshes"]
    assert first["cells"] == 120 and last["cells"] == 960
    # Numerical regression on the two lower-cost published mesh settings.
    # The independent experimental comparison is reported separately below.
    assert_allclose(first["hz"], [10.091417, 41.842620, 53.740647, 104.322405], rtol=1.0e-6)
    assert_allclose(last["hz"], [9.540585, 40.049158, 49.942907, 97.025207], rtol=1.0e-6)
    assert np.all(np.diff(last["hz"]) > 0.0)
    assert np.max(last["relative_residual"]) < 1.0e-5
    assert results["measured_mass_kg"] == 1.86
    assert_allclose(last["mass_error_pct"], 100.0 * (last["mass_kg"] / 1.86 - 1.0))
    assert_allclose(last["error_pct"], 100.0 * (np.asarray(last["hz"]) / MEASURED_HZ - 1.0))
    assert_allclose(last["change_pct"], 100.0 * (np.asarray(last["hz"]) / first["hz"] - 1.0))
    assert np.min(last["mac"]) > 0.8
    assert_allclose(np.diag(last["mac_matrix"]), last["mac"])
    assert_allclose(np.max(np.abs(last["tip_z_normalized"]), axis=1), 1.0)
    variants = results["sensitivity"]
    assert np.min(variants["full_root_clamp"]["mac"]) > 0.99
    assert variants["spanwise_grain"]["mac_matrix"][1][2] > 0.2
    middle = variants["midchord_grain"]
    delta_x = (31.866 + 46.362) / 2.0 - 21.960 / 2.0
    assert_allclose(np.tan(np.deg2rad(middle["grain_deg_from_span"])), delta_x / 30.0)
    assert_allclose(middle["mass_kg"], last["mass_kg"])
    assert middle["root_clamp_x_over_c"] == last["root_clamp_x_over_c"]
    assert np.min(middle["mac"]) > 0.95
