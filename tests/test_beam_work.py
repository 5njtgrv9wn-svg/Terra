"""Signs, endpoint alignment and independent partition checks on replay work."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from tools.beam_work import _at_common_time, _curves


def _example():
    # Q=(3,-1) on (q_h,q_theta)=(2t,t) gives (+6,-1) joules at one second.
    d = SimpleNamespace(
        count=1,
        h=np.array([[2.0, 0.0]]),
        theta=np.array([[0.0, 1.0]]),
        beam=SimpleNamespace(axis=0.35, chord=1.0),
    )
    t = np.linspace(0, 1, 12)
    q = np.column_stack((2 * t, t))
    f = np.broadcast_to([3.0, -1.0], q.shape)
    fields = dict(t=t, q=q, Q_exterior_estimate=f, Q_uvlm=-f)
    common = dict(
        start_s=0.0,
        end_s=1.0,
        exterior_estimate=dict(bending_J=6.0, torsion_J=-1.0, total_J=5.0),
        uvlm=dict(bending_J=-6.0, torsion_J=1.0, total_J=-5.0),
    )
    record = dict(
        common=common,
        native=dict(start_s=0.0, end_s=1.0),
        input_sha256={"case.json": "a"},
        trim=dict(native_end_offset_s=0.0),
        sampled_panel_projection_max_error_Nm=0.0,
    )
    return d, fields, record


def test_integrated_replay():
    d, fields, r = _example()
    out = _curves(d, fields, r)
    np.testing.assert_allclose(out["exterior_estimate_total_J"], 5 * fields["t"])
    np.testing.assert_allclose(out["uvlm_torsion_J"], fields["t"])
    np.testing.assert_allclose(out["tip_z_m"], -3.9 * fields["t"])
    with pytest.raises(ValueError, match="work"):
        _curves(d, dict(fields, Q_uvlm=fields["Q_exterior_estimate"]), r)


@pytest.mark.parametrize("key", ["common", "native", "input", "work", "trim", "projection"])
def test_identical_intervals(key):
    r = _example()[-1]
    b = deepcopy(r)
    records = {"12x24": r, "18x36": b}
    _at_common_time(records)
    if key in ("common", "native"):
        b[key]["end_s"] += 1e-7
    elif key == "input":
        b["input_sha256"]["case.json"] = "b"
    elif key == "trim":
        b["trim"]["native_end_offset_s"] = 1e-5
    elif key == "projection":
        b["sampled_panel_projection_max_error_Nm"] = 0.1
    else:
        b["common"]["uvlm"]["total_J"] = 0.0
    with pytest.raises(ValueError):
        _at_common_time(records)


@pytest.mark.parametrize("level", [16, 24, 32])
def test_same_endpoints_at_every_resolution(level):
    from tools.beam_work import PANELS, WINDOWS

    step = 0.06 / (level * 91)
    for lo, hi in WINDOWS.values():
        first = np.ceil(lo / step) * step
        stops = []
        for grid in PANELS.values():
            dt = 1 / (grid.get("m", 12) * 91)
            stop = first + np.floor((hi - first) / dt) * dt
            np.testing.assert_allclose(stop / step, round(stop / step), atol=1e-9, rtol=0)
            stops.append(stop)
        np.testing.assert_allclose(stops, stops[0], atol=1e-12, rtol=0)
