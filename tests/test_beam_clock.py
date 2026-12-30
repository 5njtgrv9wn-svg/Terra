"""Pair a wing at equal physical sample times without interpolating motion."""

import json

import numpy as np
import pytest

from tools import beam_clock, beam_grid


@pytest.mark.parametrize("code", beam_clock.OPTIONS)
def test_controls_only_change_clock(code):
    kind, n, m = beam_clock.OPTIONS[code]
    key, pilot, base = beam_clock.inputs(code)
    k, p, c = beam_grid.inputs(n, 90, kind)
    _, _, target = beam_grid.inputs(m, 90, "uniform")
    assert beam_clock.dt(base) == beam_clock.dt(target)
    assert pilot == dict(p, lattice_speed=base["lattice_speed"], ramp_steps=target["ramp_steps"])
    assert base == dict(
        c,
        lattice_speed=base["lattice_speed"],
        steps=target["steps"],
        ramp_steps=target["ramp_steps"],
    )
    assert (key == k) == (m == n)
    assert pilot == dict(base, steps=p["steps"], snapshots=2)
    assert 0 < base["lattice_speed"] <= c["lattice_speed"]


def test_generation_protects_completed_results(tmp_path):
    path = tmp_path / "controls"
    beam_clock.generate(path, beam_clock.BASE, 90)
    for code in beam_clock.BASE:
        name, short, long = beam_clock.inputs(code)
        for label, d in [(name, long), ("pilot-" + name, short)]:
            assert json.loads((path / (label + ".json")).read_text()) == d
    with pytest.raises(FileExistsError):
        beam_clock.generate(path, beam_clock.BASE, 90)
    for controls in [["u16-16"], ["u24-16", "u24-24"], ["u16-24", "u16-24"]]:
        with pytest.raises(ValueError):
            beam_clock.controls(controls, 90)


def signals(n):
    t = np.arange(1, n + 1) * (1.5 / n)
    return {k: t.copy() for k in beam_clock.FIELDS}


def test_common_time_strides_use_endpoint_pairs_only():
    first = signals(120)
    second = signals(180)
    second["inlet_m_s"] += 1.0e-7
    second["tip_z_m"][::3] = 1.0e8
    report = beam_clock.synchronous(first, second, False)
    assert report["samples"] == 60 and not report["matched"]
    assert report["peak_inlet_difference"]["inlet_m_s"] == pytest.approx(1.0e-7)
    for r in report["windows"]:
        assert r["fields"]["tip_z_m"]["relative_l2"] < 1.0e-14
    second["time_s"][-1] += 1.0e-11
    with pytest.raises(ValueError, match="physical"):
        beam_clock.synchronous(first, second, False)


@pytest.mark.parametrize("fault", ["time_s", "gust_m_s", "inlet_m_s", "tip_z_m", "clock", "length"])
def test_equal_clock_requires_exact_inlet_and_seconds(fault):
    first, second = signals(120), signals(120)
    assert beam_clock.synchronous(first, second, True)["matched"]
    if fault == "tip_z_m":
        second[fault][1] = np.nan
    elif fault == "length":
        second["CL"] = second["CL"][:-1]
    elif fault != "clock":
        second[fault][8] += 1e-14
    with pytest.raises(ValueError):
        beam_clock.synchronous(first, second, fault != "clock")
