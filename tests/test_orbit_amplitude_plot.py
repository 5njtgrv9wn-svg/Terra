"""Check the full-period and steady-load split before publishing an orbit figure."""

import numpy as np
import pytest

from tools.beam_orbit import SETTLE
from tools.orbit_amplitude import mean_component, partition, trace
from tools.orbit_amplitude_plot import phases, verify


def artificial(factor=2, change=""):
    n = 512
    count = 2
    t = np.arange(1 + n * (count + SETTLE))
    phase = 2 * np.pi * (t % n) / n
    q = np.c_[np.sin(phase), np.cos(phase)] / factor
    force = np.cos(phase) + 1.25
    h = {"Q0_Nm": force[1:].copy(), "Q1_Nm": 0 * force[1:]}
    work = (0.5 * (force[1:] + force[:-1]) * np.diff(q[:, 0]))[SETTLE * n :].reshape(
        count, n
    ) * factor**2
    if change == "work":
        work[0, 0] *= 2
    if change == "force":
        h["Q0_Nm"][-1] = np.nan
    if change == "time":
        q = q[1:]
    if change == "motion":
        q[-1, 0] += 1e-5
    return mean_component(h, q, n, factor, work), work, n


def test_constant_force_does_not_change_full_work():
    phase, work, n = artificial()
    expected = 2 * n * np.sin(2 * np.pi / n) / 2
    np.testing.assert_allclose(phase["mean_load_net_J"], np.zeros(len(work)), atol=1e-14)
    np.testing.assert_allclose(phase["scaled_cycle_mean_Q_Nm"], [[2.5, 0]] * len(work), atol=1e-14)
    np.testing.assert_allclose(phase["centered_net_J"], expected)
    np.testing.assert_allclose(phase["mean_load_peak_abs_J"], 2.5)
    assert phase["mean_load_peak_to_peak_J"] == pytest.approx(5.0)


@pytest.mark.parametrize("fault", ["force", "time", "motion", "work"])
def test_check_each_load_and_motion(fault):
    with pytest.raises(ValueError):
        artificial(change=fault)


def artificial_report():
    data = []
    for f in (1, 2):
        phase, w, n = artificial(f)
        changes = np.zeros(n, bool)
        if f == 1:
            changes[[0, -1]] = True
            start = w
            switch = changes.copy()
        events = int(changes.any())
        cycles = []
        for j, v in enumerate(w):
            total = v.sum()
            scaled = dict(total_J=total, bending_J=total, torsion_J=0.0)
            cycles.append(
                dict(
                    period=SETTLE + 1 + j,
                    scaled=scaled,
                    exterior={k: x / f**2 for k, x in scaled.items()},
                    nonharmonic=0.0,
                )
            )
        data.append(
            dict(
                angle_deg=0.05 / f,
                scale=f,
                cycles=cycles,
                display=trace(w, changes, np.zeros(n * (SETTLE + 2)), f),
                crossing=dict(
                    steps_with_change=2 * events,
                    changing_sites=events,
                    covered=events,
                    uncovered=events,
                ),
                phase_work=phase,
                changed_xyz=[[1, 2, 3]] if events else [],
                comparison=partition(start, w, switch | changes),
            )
        )
    return dict(
        runs=data,
        base=dict(beam={"wall": "sharp"}, angle_deg=0.05, steps_per_period=n, periods_scored=2),
    )


def test_phase_trace_and_crossing_match():
    a, b = verify(artificial_report())
    assert a["sites"] == 0 and b["sites"] == 1
    assert a["mean"] == pytest.approx(2 * b["mean"])
    assert phases([360], 1, 512).tolist() == [511]


@pytest.mark.parametrize(
    "key",
    [
        "angle",
        "scaled",
        "phase",
        "closure",
        "coordinates",
        "periods",
        "split",
        "sites",
        "events",
        "radius",
        "width",
        "delta",
    ],
)
def test_reject_corrupt_archive(key):
    study = artificial_report()
    r = study["runs"][0]
    if key == "angle":
        study["runs"][1]["angle_deg"] = r["angle_deg"]
    elif key == "scaled":
        r["cycles"][0]["scaled"]["bending_J"] += 0.2
    elif key == "phase":
        r["display"]["phase_deg"][2] += 0.1
    elif key == "closure":
        r["phase_work"]["mean_load_net_J"][0] += 0.1
    elif key == "coordinates":
        r["changed_xyz"] = []
    elif key == "periods":
        r["cycles"][1]["period"] += 1
    elif key == "split":
        r["phase_work"]["centered_cumulative_J"][1] += 1
    elif key == "sites":
        r["crossing"]["covered"] = 4
    elif key == "events":
        r["display"]["change_phase_deg"][0] += 0.1
    elif key == "radius":
        r["comparison"]["windows"][0]["radius_steps"] = 2
    elif key == "width":
        r["comparison"]["windows"][1]["fraction_of_period"] = 0.5
    else:
        r["comparison"]["windows"][1]["mean_change_inside_J"] = 0.3
    with pytest.raises(ValueError):
        verify(study)


def test_published_five_amplitude_series():
    import json
    from pathlib import Path

    from tools.orbit_amplitude import table

    docs = Path(__file__).parents[1] / "docs"
    r = json.loads((docs / "studies" / "orbit-amplitude.json").read_text())
    verify(r)
    assert table(r) in (docs / "orbit-amplitude.md").read_text()
    assert [x["crossing"]["changing_sites"] for x in r["runs"]] == [68, 16, 0, 0, 0]
    work = np.array([np.mean([q["scaled"]["total_J"] for q in x["cycles"]]) for x in r["runs"]])
    assert work[0] < 0 < work[1] < min(work[2:])
    assert np.ptp(work[2:]) / np.mean(work[2:]) < 0.0007
    a, b = r["runs"][-2:]

    def gap(k, field):
        return max(abs(np.asarray(a[k][field]) - b[k][field])) * 1.0e6

    assert gap("display", "mean_cumulative_J") == pytest.approx(32.896, rel=2e-5)
    assert gap("phase_work", "centered_cumulative_J") == pytest.approx(0.01255, abs=0.000005)
