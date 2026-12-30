"""Common-motion checks for the outer-grid sensitivity of small wing loads."""

import json

import numpy as np
import pytest

from tools.beam_orbit import PILOT
from tools.orbit_refinement import bridge, compare, compatible, motion, waveform

A = {"driver_sha256": "old", "source_sha256": {"a": "old"}, "astra_sha256": {"library": "same"}}
B = {
    "driver_sha256": "new",
    "source_sha256": {"a": "new"},
    "astra_sha256": {"library": "same", "refined_les.py": "id"},
}
SETTING = {"beam": {"steps": 500, "snapshots": 8}, "angle_deg": 0.05}


def test_only_outer_grid_may_change():
    box = [[10, 4, 10], [68, 90, 36]]
    b = dict(SETTING, beam=dict(SETTING["beam"], fine_box=box))
    assert compatible(SETTING, b) == box
    for a, c in ((SETTING, SETTING), (b, SETTING), (dict(SETTING, angle_deg=0.07), b)):
        with pytest.raises(ValueError, match="only"):
            compatible(a, c)


def test_check_driver_and_binary_even_when_histories_look_similar(tmp_path):
    with pytest.raises(ValueError, match="pilots"):
        bridge(A, B, tmp_path, SETTING, [])
    other = dict(B, astra_sha256={"library": "mismatch", "refined_les.py": "id"})
    with pytest.raises(ValueError, match="ASTRA"):
        bridge(A, other, tmp_path, SETTING, [])
    uniform = dict(B, astra_sha256=A["astra_sha256"])
    assert bridge(uniform, B, tmp_path, SETTING, []) is None
    pilots = [tmp_path / "old", tmp_path / "new"]
    prefix = "step\n" + "".join(f"{n + 1}\n" for n in range(PILOT))
    for path, meta in zip(pilots, (A, uniform)):
        path.mkdir()
        for k, x in {
            "case": dict(SETTING, pilot=True, beam=dict(steps=PILOT, snapshots=2)),
            "summary": {"checks": 1},
            "metadata": meta,
            "status": dict(status="complete", samples=PILOT),
        }.items():
            (path / (k + ".json")).write_text(json.dumps(x))
        (path / "history.csv").write_text(prefix)
        (path / "motion.npz").write_bytes(b"sample")
    full = tmp_path / "history.csv"
    full.write_text(prefix + "121\n")
    assert bridge(A, B, tmp_path, SETTING, pilots)["steps"] == PILOT
    with pytest.raises(ValueError, match="pilot configuration"):
        bridge(A, B, tmp_path, SETTING, pilots[::-1])
    full.write_text(prefix[:-3])
    with pytest.raises(ValueError, match="full uniform"):
        bridge(A, B, tmp_path, SETTING, pilots)
    (pilots[0] / "motion.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="motion"):
        bridge(A, B, tmp_path, SETTING, pilots)


def test_check_exact_trajectory_not_only_settings(tmp_path):
    a, b = tmp_path / "x.npz", tmp_path / "y.npz"
    fields = {k: np.ones(1) for k in ("q", "v", "a", "K", "M", "M_displaced", "step", "points")}
    np.savez(a, **fields)
    np.savez(b, **fields)
    assert motion(a, b)[0] == 1
    np.savez(b, **dict(fields, q=np.array([np.nextafter(1.0, 2.0)])))
    with pytest.raises(ValueError, match="differs in q"):
        motion(a, b)


def test_nearly_zero_mean_and_steady_part():
    a = np.array([2.0, -2.0, 2.0, -2.0])
    b = a + 0.5
    w = waveform(a, b)
    assert w["relative_error"] == 0.25
    assert w["centered_relative_error"] == 0
    assert waveform(np.ones(4), b)["centered_relative_error"] is None
    with pytest.raises(ValueError, match="undefined"):
        waveform(a * 0, b)


def test_neutral_cycle_and_stiffness_weighted_change():
    a = dict(
        period=4,
        exterior_real=[1, 0],
        exterior_imag=[0, 0],
        exterior=dict(total_J=0),
        vortex=dict(bending_J=-0.5),
    )
    b = dict(a, exterior_imag=[0, 1], exterior=dict(total_J=-0.1))
    K = np.diag([1.0, 4.0])
    row = compare(a, b, K)
    assert row["load_change_compliance_norm"] == pytest.approx(0.5)
    assert row["change_over_abs_reference_bending"] == pytest.approx(-0.2)
    with pytest.raises(ValueError, match="cycle"):
        compare(a, dict(b, period=6), K)
