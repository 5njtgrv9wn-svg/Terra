import numpy as np
import pytest

from tools.grid_phase import section
from tools.marker_study import POSITIONS, summarize, variants


def test_variants_hold_geometry_and_change_one_setting():
    inputs = dict(variants())
    assert len(inputs) == 180
    for name, c in inputs.items():
        if name.startswith("bao5"):
            before = inputs[name.replace("bao5-", "roma-")]
            assert c == dict(before, marker_kernel="bao5")
            a, b = section(before), section(c)
            assert b.flow_options == dict(a.flow_options, marker_kernel="bao5")
            assert a.steps * a.dt * a.speed_m_s / a.chord_m == pytest.approx(24)
            np.testing.assert_array_equal(
                a.structural_geometry.points, b.structural_geometry.points
            )


def history():
    records = {}
    for height in [0, *POSITIONS, *(-z for z in POSITIONS)]:
        x = 2 * np.pi * height / 1000
        mean = np.array([np.sin(x), -2 * np.sin(x), 0.5 + 0.02 * np.cos(x)])
        records[height] = dict(
            sites=None, mean=mean, prior=mean.copy(), std=np.zeros(3), mean_slip_m_s=abs(np.sin(x))
        )
    return records


def test_phase_rms_distinguishes_height_from_grid_density():
    # Equal spacing controls the measure, even with oversampling near the origin.
    records = history()
    records[15]["mean"][0] = 10.0
    records[-15]["mean"][0] = -10.0
    row = summarize(records)
    assert row["rms_CL"] == pytest.approx(2**-0.5)
    assert row["rms_CM_ea"] == pytest.approx(2**0.5)
    assert row["mean_CD"] == pytest.approx(0.5)
    assert row["range_CD"] == pytest.approx(0.04)
    assert row["max_reflection_defect"] == 0.0
    assert row["lift_slope_per_cell"] == pytest.approx(np.sin(0.01 * np.pi) / 0.005)
    assert row["secant_drift_per_cell"]["CL"] == 0.0


def test_one_full_grid_shift_must_reproduce_the_load():
    r = history()
    r[500]["mean"][0] = 0.001
    with pytest.raises(ValueError, match="integer shift"):
        summarize(r)
    del r[500]
    with pytest.raises(ValueError, match="paired"):
        summarize(r)
