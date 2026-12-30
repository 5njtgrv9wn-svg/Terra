"""Controls on the proportional-motion comparison."""

import numpy as np
import pytest

from tools.beam_orbit import SETTLE
from tools.orbit_amplitude import compare, increments, partition, ratio, scaled_motion, trace


def test_only_amplitude_changes():
    a = {"beam": {"wall": "sharp", "cells_per_chord": 24}, "angle_deg": 0.05}
    b = dict(a, angle_deg=0.025)
    assert ratio(a, b) == 2
    assert ratio(a, a) == 1
    for bad in (
        dict(b, beam=dict(b["beam"], cells_per_chord=32)),
        dict(b, angle_deg=0),
        dict(b, angle_deg=0.06),
        dict(b, pilot=True),
    ):
        with pytest.raises(ValueError):
            ratio(a, bad)


def test_check_every_prescribed_state_and_all_structural_operators(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    fixed = {k: np.array([1.0, 2.0]) for k in ("step", "points", "K", "M", "M_displaced")}
    scaled = {k: np.arange(15).reshape(5, 3) * 0.2 for k in ("q", "v", "a")}
    half = {k: x / 2 for k, x in scaled.items()}
    np.savez(a, **fixed, **scaled)
    np.savez(b, **fixed, **half)
    np.testing.assert_array_equal(scaled_motion(a, b, 2), fixed["K"])
    for k in list(fixed) + list(half):
        args = dict(fixed, **half)
        args[k] = args[k] + 0.001
        np.savez(b, **args)
        with pytest.raises(ValueError):
            scaled_motion(a, b, 2)


def test_all_scaled_increments_and_circular_windows():
    n = 1000
    z = np.zeros((2 + SETTLE) * n)
    h = {k: z.copy() for k in ("covered_sites", "uncovered_sites", "bend_J", "twist_J")}
    h["covered_sites"][::n] = 1
    h["bend_J"][::n] = 1
    h["bend_J"][n - 1 :: n] = 2
    h["twist_J"][49::n] = -1
    event, work = increments(h, n, 2.0)
    assert work.shape == (2, n)
    np.testing.assert_array_equal(work.sum(axis=1), [8.0, 8.0])
    s = partition(0 * work, work, event)
    t = s["windows"]
    assert t[0]["mean_change_inside_J"] == 4.0
    assert t[1]["mean_change_inside_J"] == 12.0
    assert t[1]["mean_change_outside_J"] == -4.0
    assert t[1]["share_of_absolute_change"] == 0.75
    assert s["delta_mean_J"] == 8.0
    assert partition(work, work, event)["windows"][0]["share_of_absolute_change"] is None
    out = trace(work, event, h["bend_J"], 2.0)
    assert out["mean_cumulative_J"][-1] == 8.0
    assert out["phase_deg"][-1] == 360.0
    assert out["change_phase_deg"][0] == 360 / n
    with pytest.raises(ValueError):
        partition(work, work[:1], event)
    h["covered_sites"][-1] = 1
    with pytest.raises(ValueError, match="recur"):
        increments(h, n, 2.0)


def test_phasor_scales_linearly_with_motion_and_work_quadratically():
    def example(f):
        return dict(
            period=4,
            exterior_real=[f, 0],
            exterior_imag=[0, 2 * f],
            exterior={"total_J": 3 * f * f},
            vortex={"bending_J": -f * f},
            exterior_nonharmonic_fraction=0.1,
            balance={},
            relative_error_compliance_norm=0.2,
        )

    a = {"cycles": [example(1.0)]}
    b = {"cycles": [example(0.5)]}
    row = compare(a, b, 2.0, np.eye(2))[0]
    assert row["scaled"]["total_J"] == 3.0
    assert row["load_change_compliance_norm"] == 0.0
    b["cycles"][0]["exterior_real"][0] += 0.5
    assert compare(a, b, 2.0, np.eye(2))[0]["load_change_compliance_norm"] == pytest.approx(
        1 / np.sqrt(5)
    )
    b["cycles"][0]["period"] = 5
    with pytest.raises(ValueError, match="mismatched"):
        compare(a, b, 2.0, np.eye(2))
    with pytest.raises(ValueError, match="missing"):
        compare(a, {"cycles": []}, 2.0, np.eye(2))
