"""Audit the registration experiment independently of any flow solve."""

from pathlib import Path

import numpy as np
import pytest

from terra.output import save_json
from tools import harmonic_registration as study
from tools.grid_phase import read_json, section
from tools.harmonic_replay import carrier
from tools.harmonic_section import METHODS, trajectory
from tools.harmonic_transfer import occupancy

ARCHIVES = Path(__file__).resolve().parents[1] / "docs" / "studies"
ORBITS = ARCHIVES / "harmonic-orbits.json"
BRACKET = ARCHIVES / "harmonic-bracket.json"
REPLAY = ARCHIVES / "harmonic-replay.json"


def test_design_and_source_trajectory():
    tests = study.matrix(ORBITS)
    all_cases = study.matrix(ORBITS, BRACKET)
    assert len(tests) == 27 and len(all_cases) == 43
    assert set(tests).issubset(all_cases)
    reference = tests["fitted-roma-center"][2]
    assert reference.amplitude == pytest.approx(0.007602062088166483)
    expected = {"below": 0.98, "above": 1.02}
    offsets = {m: [] for m in METHODS}
    for group, i, test in all_cases.values():
        assert test.offset == i / 16
        cfg = section(test.config()["section"])
        assert cfg.offset_dx == -test.offset
        assert cfg.threads == 1 and test.steps == 24084
        assert (test.n, test.speed, test.period) == (24, 9, 3214)
        assert (test.heave_sine, test.heave_cosine, test.prefix) == (
            reference.heave_sine,
            reference.heave_cosine,
            reference.prefix,
        )
        if group == "fitted":
            offsets[test.method].append(test.offset)
            assert test.amplitude == reference.amplitude
        else:
            assert test.method == "sharp" and i != 0
            assert test.amplitude == pytest.approx(
                read_json(BRACKET)["threshold_rad"] * expected[group]
            )
    for values in offsets.values():
        np.testing.assert_array_equal(
            sorted(v for v in values if v), -0.5 + (np.arange(8) + 0.5) / 8
        )
        assert values.count(0) == 1


def test_half_cycle_translated_section_is_reflected():
    cases = study.matrix(ORBITS)
    a = cases["fitted-sharp-up5"][2]
    b = cases["fitted-sharp-down5"][2]
    s = section(a.config()["section"])
    with carrier(a):
        q = trajectory(a, s.dt)[0][-a.period :]
    np.testing.assert_allclose(np.roll(q, a.period // 2, axis=0), -q, rtol=0, atol=2e-16)
    states = []
    for test in (a, b):
        occ = occupancy(s.structural_geometry, test, np.vstack([q[-1], q]))
        states.append(occ[:, 1:])
    np.testing.assert_equal(states[0], np.roll(states[1], a.period // 2, axis=1))


def test_translation_can_toggle_diagonal_between_exterior_sites():
    cases = study.matrix(ORBITS, BRACKET)
    test = cases["below-sharp-up7"][2]
    s = section(test.config()["section"])
    with carrier(test):
        q = trajectory(test, s.dt)[0][-test.period :]
    _, switches = occupancy(s.structural_geometry, test, np.vstack([q[-1], q]))
    assert not switches.any()
    lines = study.line_events(s, 0.04 * q[:, 0], q[:, 1])
    assert len(lines) == 1
    row = lines[0]
    assert (row["normal"], row["bound"]) == ("x-z", "max")
    np.testing.assert_array_equal(row["levels"], [23.5, 23.5])
    np.testing.assert_array_equal(row["steps"], [1560, 3117])
    other = section(cases["below-sharp-up1"][2].config()["section"])
    assert study.line_events(other, 0.04 * q[:, 0], q[:, 1]) == []


def test_midpoints_cancel_smooth_periodic_terms_until_eighth_harmonic():
    values = {k: np.cos(2 * np.pi * k / 16) for k in study.POSITIONS}
    result = study.spread(values)
    assert result["center"] == 1
    assert result["mean"] == pytest.approx(0.0)
    assert result["rms_spread"] == pytest.approx(1 / np.sqrt(2))
    values = {k: np.cos(np.pi * k) for k in study.POSITIONS}
    result = study.spread(values)
    # Matching split rules can alias the same high harmonic.
    assert result["half_split_difference"] == pytest.approx(0)
    assert result["mean"] == pytest.approx(-1)
    assert result["midpoint_reverses_center"]
    assert result["signs_opposing_center"] == 8


def test_split_and_pair_signs():
    # A large center must have zero weight in the shifted means.
    values = {k: float(k + abs(k)) for k in study.POSITIONS}
    values[0] = -1.0e6
    result = study.spread(values)
    assert result["mean"] == pytest.approx(4)
    np.testing.assert_equal(result["mean_by_abs_offset"], [1, 3, 5, 7])
    np.testing.assert_equal(result["split_means"], [3, 5])
    assert result["half_split_difference"] == 1.0
    assert result["max_pair_difference"] == 14.0
    assert result["signs_opposing_center"] == 4


def test_reflection_matches_signed_moment_and_lift():
    phase = np.arange(24) * np.pi / 12
    plus = np.column_stack(
        [0.4 * np.sin(phase) + 0.1 * np.cos(2 * phase), 0.02 + 0.09 * np.sin(phase)]
    )
    minus = -np.roll(plus, 12, axis=0)
    np.testing.assert_allclose(study.half_cycle_defect(plus, minus), [0.0, 0.0])
    np.testing.assert_allclose(study.half_cycle_defect(plus, minus + [0.04, -0.005]), [0.04, 0.005])
    with pytest.raises(ValueError, match="even periods"):
        study.half_cycle_defect(plus[1:], minus[1:])


@pytest.mark.parametrize("malformed", ["missing", "nan", "extra"])
def test_spread_requires_all_finite_cases(malformed):
    data = dict.fromkeys(study.POSITIONS, 1.0)
    if malformed == "missing":
        del data[-7]
    elif malformed == "extra":
        data[2] = 1.0
    else:
        data[-7] = np.nan
    with pytest.raises(ValueError, match="finite"):
        study.spread(data)


def synthetic(base):
    return dict(
        work=base,
        cycle_work=[base] * 5,
        direct_wall_work=base,
        residual_fraction=[0.0, 0.0],
        half_step_work=[base] * 2,
    )


def test_unsteady_center_suppresses_reversal_claim():
    records = {k: synthetic(1.0 if k else -1.0) for k in study.POSITIONS}
    screen = study.summarize(records)["temporal_screen"]
    assert screen["reversal_survives_screen"]
    assert screen["opposite_offsets"] == sorted(k / 16 for k in study.POSITIONS if k)
    records[0]["cycle_work"] = [-1.0, -1.0, -2.0, -2.0, 1.0]
    result = study.summarize(records)
    assert result["midpoint_reverses_center"]
    assert not result["temporal_screen"]["reversal_survives_screen"]
    assert not result["temporal_screen"]["opposite_offsets"]
    records[0]["cycle_work"][-1] = -1.0
    with pytest.raises(ValueError, match="three late cycles"):
        study.summarize(records)


def test_pairwise_method_difference_treats_the_same_offsets_together():
    bias = {k: float(k * k) for k in study.POSITIONS}
    rows = {
        "roma": {k: synthetic(v + (0.5 if k else -0.5)) for k, v in bias.items()},
        "sharp": {k: synthetic(v) for k, v in bias.items()},
    }
    delta = study.comparison(rows)["paired_difference"]["roma_minus_sharp"]
    assert delta["mean"] == 0.5
    assert delta["center"] == -0.5
    assert delta["rms_spread"] == 0.0
    assert delta["temporal_screen"]["reversal_survives_screen"]


def test_method_period_drift_need_not_be_synchronized():
    left = {k: synthetic(1.0) for k in study.POSITIONS}
    right = {k: synthetic(0.5 if k else 2.0) for k in study.POSITIONS}
    # Both signals drift by the same amount. Simultaneous subtraction
    # would conceal that separate period choices can reverse the sign.
    for k in study.POSITIONS[1:]:
        left[k]["cycle_work"][-3:] = [0.7, 1.0, 1.3]
        right[k]["cycle_work"][-3:] = [0.2, 0.5, 0.8]
    screen = study.temporal_screen(left, right)
    np.testing.assert_allclose(screen["pooled_range"], [-0.1, 1.1])
    assert not screen["reversal_survives_screen"]


def test_replay_hash_and_repeatability(tmp_path):
    old = {
        r["section"]: {0: r["record"]}
        for r in read_json(REPLAY)["records"]
        if r["orbit"] == "diffuse"
    }
    stats = study.replay_parity(old, ORBITS, REPLAY)
    assert all(
        v["work_change"] == 0.0 and v["same_history"] and v["same_samples"] for v in stats.values()
    )
    data = read_json(BRACKET)
    data["orbits_sha256"] = "stale"
    archive = tmp_path / "stale.json"
    save_json(archive, data)
    with pytest.raises(ValueError, match="different input trajectories"):
        study.matrix(ORBITS, archive)


def test_first_crossing_case_integrity(tmp_path):
    data = read_json(BRACKET)
    data["cases"]["below"]["pitch_rad"] *= 0.95
    archive = tmp_path / "wrong.json"
    save_json(archive, data)
    with pytest.raises(ValueError, match="bracket pitch"):
        study.matrix(ORBITS, archive)


def test_phase_work_is_averaged_before_measuring_drift():
    rows = {k: synthetic(0.1 * k) for k in study.POSITIONS}
    for k, record in rows.items():
        record["cycle_work"][0] += 0.2 * k
        record["plunge_work"] = -0.1 * k * k
        record["pitch_work"] = record["work"] - record["plunge_work"]
    result = study.summarize(rows)
    np.testing.assert_allclose(result["mean_periods"], 0.0, atol=1e-14)
    assert result["max_previous_two_drift"] == pytest.approx(0.7)
    assert result["components"]["plunge_work"]["mean"] == pytest.approx(-2.1)
    rows[7]["pitch_work"] += 1.0
    with pytest.raises(ValueError, match="averaged plunge"):
        study.summarize(rows)
