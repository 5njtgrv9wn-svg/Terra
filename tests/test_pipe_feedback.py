"""Paired pressure-pulse controls use common clocks and match the speed of sound."""

from __future__ import annotations

import numpy as np
import pytest

from terra.crossflow import Crossflow
from tools.pipe import cases
from tools.pipe_feedback import PAIRS, difference, peaks, relative_grid_difference


def test_paired_inputs_only_change_load_on_one_grid():
    configs = cases(feedback=True)
    lengths = []
    for name, ctrl in PAIRS.items():
        cfg = dict(configs[name])
        assert dict(cfg, bore=dict(cfg["bore"], inlet=0.0)) == configs[ctrl]
        cfg.pop("kind")
        gas = Crossflow(**cfg)
        expected = 173.20508075688772 if name in {"pulse", "gas18"} else 346.41016151377545
        assert gas.dx / (np.sqrt(3) * gas.dt_s) == pytest.approx(expected)
        lengths.append((gas.dt_s * gas.ramp_steps, gas.dt_s * gas.steps))
    np.testing.assert_allclose(lengths, [lengths[0]] * len(lengths), atol=1e-14)


def synthetic(steps, multiplier):
    t = np.arange(1, steps + 1) * 0.01 / steps
    data = {
        k: multiplier * scale * np.maximum(0, t - 0.005)
        for k, scale in [
            ("midpoint_p_Pa", 1),
            ("radial_m", 0.1),
            ("gas_drag_N", -2),
            ("diametral_x_Pa", 0.8),
            ("center_x_m", 0.2),
        ]
    }
    return dict(time_s=t, **data)


def test_time_matching_and_peak_sign():
    a, b = synthetic(100, 0.9), synthetic(150, 1)
    x = difference(a, synthetic(100, 0), 0.005)
    y = difference(b, synthetic(150, 0), 0.005)
    assert peaks(y)["gas_drag_N"]["signed_peak"] == pytest.approx(-0.01)
    metrics = relative_grid_difference(x, y)
    assert metrics["samples"] == 17
    assert metrics["relative_L2"]["gas_drag_N"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="clocks"):
        difference(a, b, 0.005)
    c = synthetic(100, 0)
    c["radial_m"][5] = 1e-18
    with pytest.raises(ValueError, match="before"):
        difference(a, c, 0.005)
