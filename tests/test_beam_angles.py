"""Matched physical cases and independent energy checks at finite rotation."""

import numpy as np
import pytest

from terra.beam_rotation import RotatingBeam
from terra.cli import execute
from tools.beam_angles import _delta, _nonlinear_checks, _pair, _rotating_frames
from tools.beam_replay import accepted_record
from tools.beam_study import case, history


def test_pair_is_strict_and_comparison_respects_amplitude():
    a = case("roma")
    b = case("roma", control="rotating")
    _pair(a, b)
    with pytest.raises(ValueError, match="order"):
        _pair(b, a)
    with pytest.raises(ValueError, match="only"):
        _pair(a, dict(b, cells_per_chord=24))
    x = np.array([-1, 1, 2.0])
    m = _delta(x, -2 * x)
    assert m["relative_l2_difference"] == pytest.approx(3)
    assert m["correlation"] == pytest.approx(-1)
    z = _delta(np.zeros_like(x), x)
    assert z["correlation"] is None and z["relative_l2_difference"] is None


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["roma", "sharp"])
def test_cantilever_endpoint_audit(tmp_path, wall):
    pytest.importorskip("astra_les")
    cfg = dict(
        case(wall, control="rotating"),
        steps=24,
        ramp_steps=9,
        snapshots=7,
        cells_per_chord=10,
        shape=[10, 12, 2],
        clearance=[1, 1, 0.8, 1],
        gust_frequency_Hz=100.0,
        gust_amplitude_m_s=0.5,
    )
    root = tmp_path / "run"
    execute(cfg, root)
    c, b, n, damping, r = accepted_record(root, motion="rotating")
    dyn = RotatingBeam(c, c.structural_geometry, b, n, damping)
    h = history(root / "history.csv", c.steps)
    assert _rotating_frames(root, dyn, r, h)["frames"] == 7
    audit = _nonlinear_checks(dyn, r, h)
    assert audit["peak_energy_J"] > 0 and audit["min_section_jacobian"] > 0
    assert audit["peak_equilibrium_error_Nm"] < 1e-10
    assert audit["peak_energy_error_J"] < 1e-14
    with pytest.raises(ValueError, match="energy balance"):
        _nonlinear_checks(dyn, r, dict(h, energy_error_J=h["energy_error_J"] + 1e-4))
    r["Q"][-1, 0] += 1e-5
    with pytest.raises(ValueError, match="virtual work"):
        _rotating_frames(root, dyn, r, h)
    with pytest.raises(ValueError, match="equilibrium"):
        _nonlinear_checks(dyn, r, h)


def test_pulse_pair_requires_the_same_two_models_and_retains_extrema():
    from copy import deepcopy

    from tools.beam_angle_plot import paired

    t = np.linspace(0.0001, 1.5, 601)
    x = np.sin(4 * np.pi * t)
    trace = dict(twist_deg=x, tip_z_m=0.05 * x, max_rotation_rad=0.02 * abs(x))
    score = dict(
        peak_twist_deg=max(abs(x)),
        peak_tip_m=max(abs(x)) * 0.05,
        max_rotation_rad=max(abs(x)) * 0.02,
    )
    large = dict(
        case=case("roma", control="rotating"),
        astra_sha256={"flow": "abc"},
        trace=dict(time_s=t, linear=trace, rotating=trace),
        runs={k: dict(summary=score) for k in ("linear", "rotating")},
    )
    small = dict(large, case=case("roma", control="rotating-small"))
    a, b = paired(small, large)
    np.testing.assert_array_equal(a[0], b[0])
    with pytest.raises(ValueError, match="increasing"):
        paired(large, small)
    with pytest.raises(ValueError, match="same model"):
        paired(small, dict(large, astra_sha256={}))
    with pytest.raises(ValueError, match="same model"):
        paired(small, dict(large, case=case("sharp", control="rotating")))
    bad = deepcopy(large)
    bad["trace"]["linear"]["tip_z_m"] = x
    with pytest.raises(ValueError, match="tip_z_m"):
        paired(small, bad)
    bad = deepcopy(large)
    bad["trace"]["time_s"][-1] = 1.499
    with pytest.raises(ValueError, match="histories"):
        paired(small, bad)
