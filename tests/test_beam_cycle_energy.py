"""Phase matched work must recover a pole even with large intra-cycle energy ripple."""

import numpy as np
import pytest

from tools.beam_cycle_energy import _cross, matched, phase_checks


@pytest.mark.parametrize("rate", [0, 0.053, -0.094])
@pytest.mark.parametrize("phase", [0.0, 0.293])
def test_periodic_energy_ratio(rate, phase):
    t = np.arange(0, 1.2321, 0.0001)
    a = 2 * np.pi * 10 * t + phase
    y = np.exp(rate * t) * np.sin(a)
    e = (1.0 + 0.5 * np.sin(2 * a + 0.3)) * 1.0e-9 * np.exp(2 * rate * t)
    d = matched(t, y, e, np.diff(e), 10.0)
    for sign in ("rising", "falling"):
        row = d[sign]
        assert row["cycles"] >= 11
        assert abs(row["log_growth_per_s"] - rate) < 2e-8
        np.testing.assert_allclose(row["period_range_per_s"], rate, atol=2e-8)
        np.testing.assert_allclose(row["periods_s"], 0.1, atol=2e-12)
        assert abs(row["final_J"] - row["initial_J"] - row["net_J"]) < 1e-22
        assert row["peak_cycle_defect_J"] < 1e-22
    # The unmatched endpoints span different phases and can suggest the wrong sign.
    assert np.log(e[-1] / e[0]) / (2 * t[-1]) - rate < -0.20


def test_finite_endpoint_and_tangent_zeros():
    y = np.array([0, 1, 0, 1, 0, -1, 0, 1, -1, 0])
    t = np.arange(y.size, dtype=float)
    np.testing.assert_array_equal(_cross(t, y, +1), [0, 6, 9])
    np.testing.assert_array_equal(_cross(t, y, -1), [4, 7.5])


def test_insufficient_ambiguous_or_absent_cycles():
    t = np.arange(29.0)
    y = np.tile([0.0, 1.0, 0.0, -1.0], 8)[: len(t)]
    e = np.ones_like(t)
    assert "fewer" in matched(t, y + 3, e, np.diff(e), 0.25)["rising"]["reason"]
    assert "irregular" in matched(t, y, e, np.diff(e), 2.0)["falling"]["reason"]
    e[4] = 0.0
    assert "zero" in matched(t, y, e, np.diff(e), 0.25)["rising"]["reason"]
    assert "zero" not in matched(t, y, e, np.diff(e), 0.25)["falling"].get("reason", "")


@pytest.mark.parametrize("idx", [0, 1, 2, 3, 4])
def test_bad_inputs(idx):
    values = [np.arange(10.0), np.ones(10), np.ones(10), np.zeros(9), 10.0]
    values[idx] = [np.zeros(10), np.full(10, np.nan), np.full(10, -1), np.ones(9), -1][idx]
    with pytest.raises(ValueError):
        matched(*values)


def test_phase_analysis_uses_right_increment_and_only_inside_window():
    t = np.arange(40.0)
    y = np.tile([0.0, 1.0, 0.0, -1.0], 10)
    e = np.exp(-t * 0.01)
    h = dict(
        time_s=t, twist_deg=y, kinetic_J=e / 4, elastic_J=e * 3 / 4, work_J=np.r_[0, np.diff(e)]
    )
    rec = dict(C=np.zeros((2, 2)), M_displaced=np.zeros((2, 2)))
    h["work_J"][4] = 1e5
    h["work_J"][37] = 1e5
    assert phase_checks(h, rec, 4, 36, None).get("reason")
    q = phase_checks(h, rec, 4.0, 36.0, 0.25)["rising"]
    assert q["cycles"] == 8 and q["start_s"] == 4 and q["end_s"] == 36
    assert q["log_growth_per_s"] == pytest.approx(-0.005)
    for field in rec:
        with pytest.raises(ValueError, match="damping"):
            phase_checks(h, {**rec, field: np.eye(2)}, 4, 36, 0.25)
