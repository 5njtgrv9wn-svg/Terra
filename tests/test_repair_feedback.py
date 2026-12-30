"""Keep the changing geometry, exact transient peak and all three fluids in the audit."""

import numpy as np
import pytest

from terra.output import sha256
from tools.repair_feedback import changes, metrics, trace, verify_source


def test_require_two_distinct_inputs_and_protect_mass(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        for f in ["case.json", "fields.npz", "envelope.npz"]:
            (d / f).write_bytes(d.name.encode())
    cut = tmp_path / "binary.npz"
    cut.write_bytes(b"physical")
    study = dict(
        cut_binary_sha256=sha256(cut),
        initial_mass_kg=3,
        final_mass_kg=2,
        histories=[
            dict(source={p.stem + "_sha256": sha256(p) for p in d.iterdir()}) for d in (a, b)
        ],
    )
    verify_source(tmp_path, study, (a, b))
    with pytest.raises(ValueError, match="different"):
        verify_source(tmp_path, study, (b, a))
    study["initial_mass_kg"] = 1
    with pytest.raises(ValueError, match="budget"):
        verify_source(tmp_path, study, (a, b))
    cut.write_bytes(b"changed")
    with pytest.raises(ValueError, match="geometry"):
        verify_source(tmp_path, study, (a, b))


def test_always_include_native_peaks_and_check_input_work():
    keys = (
        "step",
        "time_s",
        "tip_z_m",
        "cell_stress_Pa",
        "min_separation_ratio",
        "lift_N",
        "front_mean_Pa",
        "aft_mean_Pa",
        "work_J",
        "front_work_J",
        "aft_work_J",
        "outer_work_J",
        "stress_cell_id",
        "stress_gauss",
    )
    n = 8001
    h = np.zeros(n, dtype=[(key, float) for key in keys])
    h["step"] = np.arange(1, n + 1)
    h["time_s"] = 2e-6 * h["step"]
    h["cell_stress_Pa"][113] = 40000
    h["tip_z_m"][114] = -0.001
    h["min_separation_ratio"] = 1
    h["min_separation_ratio"][115] = 0.97
    h["work_J"] = 0.3
    h["front_work_J"] = 0.15
    h["aft_work_J"] = -0.05
    h["outer_work_J"] = 0.2
    peak = dict(
        accepted_steps=n, stress_step=114, stress_cell_id=0, stress_gauss=0, peak_stress_Pa=40000
    )
    result = metrics(h, peak)
    assert result["peak_tip_step"] == 115
    assert result["least_gap_step"] == 116
    assert result["net_work_J"]["aft"] == pytest.approx(-0.05 * n)
    assert {114, 115, 116} <= set(trace(h)["step"])
    with pytest.raises(ValueError, match="peak"):
        metrics(h, dict(peak, stress_step=111))
    h["front_work_J"][1] += 1.0e-6
    with pytest.raises(ValueError, match="work"):
        metrics(h, peak)


def test_changes_use_the_requested_reference():
    base = dict(
        mass_kg=3,
        first_mode_Hz=10,
        peak_tip_m=0.002,
        min_separation=0.9,
        late_tip_std_m=1e-4,
        peak=dict(peak_stress_Pa=100.0),
    )
    cut = dict(base, peak=dict(peak_stress_Pa=50.0), peak_tip_m=0.0021)
    r = changes(cut, base)
    assert r["peak_stress_Pa"] == -0.5
    assert r["peak_tip_m"] == pytest.approx(0.05)


def test_judge_motion_by_matching_physical_geometry():
    from tools.repair_feedback import match_motion

    a = dict(cut_binary_sha256="one", selected_path=[1], motion={"peak": 2})
    b = dict(cut_binary_sha256="two", selected_path=[4], motion={"peak": 3})
    report = dict(a, layer_options={"6": b}, pressure_sweep={"1": 42})
    sa, sb = ({k: v for k, v in row.items() if k != "motion"} for row in (a, b))
    assert match_motion(report, sa) == a["motion"]
    assert match_motion(report, sb) == b["motion"]
    with pytest.raises(ValueError, match="different"):
        match_motion(report, dict(sb, selected_path=[2]))
    with pytest.raises(ValueError, match="one matching"):
        match_motion(dict(report, layer_options={"6": a}), sa)
