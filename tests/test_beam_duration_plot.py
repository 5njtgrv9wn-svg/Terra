"""Verify the archived 91–92% duration comparison and the retrospective energy fit."""

import json

import numpy as np
import pytest

from terra.output import sha256
from tools import beam_duration_plot as duration


@pytest.mark.parametrize("sigma", [-0.094, 0.0, 0.041])
def test_fitted_energy_recovers_phase_and_can_fall_during_growth(sigma):
    # 5.25 periods. Initial displacement is large, final velocity is large.
    t = np.linspace(0, 0.525, 1051)
    s = sigma + 20j * np.pi
    mass = np.array([[1.0, 0.11], [0.11, 0.7]])
    stiffness = (20 * np.pi) ** 2 * np.array([[2.2, -0.3], [-0.3, 0.9]])
    a = np.array([1.0, -0.2 + 0.3j])
    motion = np.exp(s * t[:, None]) * a
    q, v = motion.real, (s * motion).real
    direct = (np.sum(q * (q @ stiffness), axis=1) + np.sum(v * (v @ mass), axis=1)) / 2
    row, measured = duration.fit(t, q, v, mass, stiffness, 10, sigma)
    np.testing.assert_allclose(measured, a * np.exp(s * t[1:].mean()), atol=1e-13)
    mean, energy = duration.energy_model(row, t)
    np.testing.assert_allclose(energy, direct, rtol=1e-12)
    assert mean[-1] / mean[0] == pytest.approx(np.exp(2 * sigma * t[-1]))
    assert row["relative_energy_error"] < 1e-12
    assert row["model_rate_per_s"] < 0


def test_a_nonzero_first_work_increment_is_outside_the_motion_fit():
    t = np.linspace(0, 0.91, 911)
    z = np.exp((0.05 + 50j) * t[:, None])
    q, v = z.real.copy(), z.imag.copy()
    args = np.eye(1), np.eye(1), 50 / (2 * np.pi), 0.05
    original, shape = duration.fit(t, q, v, *args)
    q[0] = 20
    changed, new_shape = duration.fit(t, q, v, *args)
    np.testing.assert_allclose(shape, new_shape)
    assert original["start_J"] != changed["start_J"]
    assert original["ripple_fraction"] < 1e-12
    assert original["model_rate_per_s"] == changed["model_rate_per_s"]
    assert original["relative_energy_error"] < 1e-12 < changed["relative_energy_error"]


@pytest.fixture
def records():
    return [
        json.loads((duration.STUDIES / f"beam-duration{suffix}.json").read_text())
        for suffix in ("", "-sweep", "-phase")
    ]


def test_original_prefix_and_late_modes(records):
    study, sweep, phase = records
    duration.verify(*records)
    tracking = json.loads((duration.STUDIES / "beam-tracking.json").read_text())
    for speed, run in zip(duration.SPEEDS, study["runs"].values()):
        source = tracking["inputs"][str(speed)]
        assert all(source["sha256"][k] == digest for k, digest in run["prefix"]["sha256"].items())
        assert run["blocks"][0]["direction"] == source["combined_screen"]["direction"]
        assert run["summary"]["total_covered_sites"] == run["summary"]["total_uncovered_sites"] == 0
        assert run["summary"]["max_iterations"] == 2
    assert [row["direction"] for row in sweep["rows"]] == ["decay", "growth"]
    assert min(phase["mass_mac"]) > 0.99981
    assert min(sweep["adjacent"][0]["mass_mac"]) > 0.99982
    assert sweep["adjacent"][0]["matched"]
    a, b = sweep["rows"]
    (bracket,) = sweep["brackets"]
    u, v = a["speed_m_s"], b["speed_m_s"]
    assert bracket["limits_m_s"] == [u, v]
    for ca, cb, speed in zip(a["checks"], b["checks"], bracket["window_secants_m_s"]):
        wa, wb = ca["twist_per_s"], cb["twist_per_s"]
        assert speed == pytest.approx(u - wa * (v - u) / (wb - wa))
        assert 25.43352 < speed < 25.43353


def test_phase_check_does_not_override_a_failed_screen(records):
    study, _, phase = records
    key = duration.stem(92, 16)
    a, b, c = study["runs"][key]["blocks"]
    assert a["checks"][0]["same_phase"]["falling"]["log_growth_per_s"] < 0
    assert b["direction"] == "uncertain" and b["issues"] == ["motion and energy sign"]
    for w in b["checks"]:
        assert w["twist_per_s"] > 0 > w["energy_per_s"]
    for block in (b, c):
        for w in block["checks"]:
            for sign in ("rising", "falling"):
                assert min(w["same_phase"][sign]["cycle_growth_per_s"]) > 0
    fit = phase["runs"][key]["fits"][5]
    assert fit["ripple_fraction"] == pytest.approx(0.1646293)
    assert fit["model_rate_per_s"] == pytest.approx(b["checks"][-1]["energy_per_s"], abs=3e-5)
    assert fit["relative_energy_error"] < 0.000051


@pytest.mark.parametrize("fault", ["build", "hash", "screen", "phase", "MAC", "net"])
def test_reject_inconsistent_archive(records, fault):
    study, sweep, phase = records
    speed = duration.stem(91, 16)
    check = study["runs"][speed]["blocks"][1]["checks"][1]
    if fault == "build":
        study["common"]["source_sha256"] = {}
    elif fault == "hash":
        sweep["rows"][0]["files"]["history.csv"] = "another"
    elif fault == "screen":
        sweep["rows"][0]["direction"] = "growth"
    elif fault == "phase":
        check["same_phase"]["falling"]["periods_s"][1] *= 0.9
    elif fault == "MAC":
        phase["mass_mac"][-1] *= 0.8
    elif fault == "net":
        phase["runs"][speed]["fits"][1]["start_J"] *= 1.1
    with pytest.raises(ValueError):
        duration.verify(*records)


def test_table_matches_the_report_and_archive(capsys):
    duration.main([])
    doc = (duration.STUDIES.parent / "beam-duration.md").read_text()
    assert capsys.readouterr().out.strip() in doc
    assert "figures/beam-duration.png" in doc
    assert (duration.STUDIES.parent / "figures/beam-duration.png").is_file()


def test_figure_keeps_actual_endpoints_separate_from_whole_cycles(records, tmp_path):
    pytest.importorskip("matplotlib")
    fig = duration.figure(records[0], records[2])
    _, b = fig.axes
    _, fixed, equal = b.lines
    assert np.diff(fixed.get_ydata())[0] < 0
    assert (np.diff(equal.get_ydata()) > 0).all() and len(equal.get_ydata()) == 8
    assert fixed.get_xdata()[0] < min(equal.get_xdata()) < max(equal.get_xdata()) < 3
    out = tmp_path / "figure.png"
    fig.savefig(out, dpi=80)
    before = sha256(out)
    with pytest.raises(SystemExit):
        duration.main(["--out", str(out)])
    assert sha256(out) == before
