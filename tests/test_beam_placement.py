"""Zero-gust controls and reflected vertical placements on refined grids."""

import numpy as np
import pytest

from terra.beam_wing import beam_case
from tools.beam_placement import FIELDS, LAYOUTS, _pair, inputs, table


@pytest.mark.parametrize("n", [16, 24, 32])
def test_hold_initial_kinematics_and_duration(n):
    cases = {}
    for layout in LAYOUTS:
        a, short, long = inputs(n, layout, False)
        b, pilot, gust = inputs(n, layout, True)
        assert a.endswith("-still") and b.endswith("-gust")
        assert gust == dict(long, gust_amplitude_m_s=0.0002)
        assert short == dict(pilot, gust_amplitude_m_s=0.0)
        assert short["steps"] < long["steps"]
        c = beam_case({k: v for k, v in gust.items() if k != "kind"})[0]
        assert c.dt * c.steps == pytest.approx(0.25, abs=1e-12)
        offset = -c.flow_options["origin"][2] / c.dx
        if layout == "uniform":
            assert c.fine_box is None
        else:
            a, b = c.fine_box
            gap = (a[2] + b[2]) * 0.5 - offset
            target = {"reference": 0.5, "centered": 0.0, "displaced": 1.0}
            assert abs(gap) == pytest.approx(target[layout], abs=1e-12)
        cases[layout] = c
    for c in cases.values():
        assert np.array_equal(
            c.structural_geometry.points, cases["uniform"].structural_geometry.points
        )
    assert abs(cases["centered"].offset_dx - cases["displaced"].offset_dx) == 1


def test_independent_difference_is_not_difference_of_norms():
    a = {k: np.array([1.0, 2.0, 3.0]) for k in FIELDS}
    a.update(inlet_m_s=np.ones(3), time_s=np.array([0.1, 0.2, 0.3]), gust_m_s=np.zeros(3))
    b = dict(a, twist_deg=-a["twist_deg"], gust_m_s=np.arange(3.0))
    pair = _pair(a, b)
    assert pair["twist_deg"]["still_to_gust_rms"] == pytest.approx(1)
    assert pair["twist_deg"]["difference_to_gust_rms"] == pytest.approx(2)
    assert pair["CL"]["difference_to_gust_rms"] == pytest.approx(0)
    assert _pair(a, dict(b, CL=np.zeros(3)))["CL"]["still_to_gust_rms"] is None
    for key in ["time_s", "inlet_m_s", "gust_m_s"]:
        with pytest.raises(ValueError):
            _pair(a, dict(b, **{key: np.zeros(3)}))
    row = dict(still=dict(wing_index=36.0, box_offset_dx=0.0), signals=pair)
    assert "| 24-centered | 36.0 | +0.0" in table(dict(pairs={"24-centered": row}))


def test_invalid_request():
    for args in [(20, "uniform", False), (16, "bad", True), (32, "reference", 1)]:
        with pytest.raises(ValueError):
            inputs(*args)
