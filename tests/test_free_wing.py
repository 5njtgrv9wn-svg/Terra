"""Work, amplitude scaling and failure reporting for free mounted wings."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tools.free_wing import collect, integrate, mechanics, scaling
from tools.wing_matrix import matrix


def record(rotating=False):
    n = 2000
    dt = 0.0005
    t = dt * np.arange(1, n + 1)
    c = SimpleNamespace(
        steps=n,
        dt=dt,
        chord_m=0.08,
        speed_m_s=5,
        support_motion="rotating" if rotating else "linear",
    )
    h = 0.25 * t
    angle = 0.2 * t
    f = 2 * t
    moment = 3 * t
    plunge = 0.25 * np.diff(t**2, prepend=0.0)
    pitch = 0.30 * np.diff(t**2, prepend=0.0)
    energy = 0.55 * t**2
    damping = 0.001 * t
    flex = damping * 0.75 if rotating else damping.copy()
    d = dict(
        step=np.arange(1, n + 1),
        time_s=t,
        ratio=0.1 * t,
        pitch_deg=np.rad2deg(angle),
        plunge_m=0.04 * h,
        tip_z_m=t,
        gust_m_s=np.where(t < 0.15, 0.01 * np.sin(20 * t), 0.0),
        inlet_m_s=0 * t + 5,
        upstream_z_m_s=h,
        wake_z_m_s=h,
        elastic_twist_deg=t,
        kinetic_J=energy * 0.75,
        elastic_J=energy * 0.25,
        work_J=plunge + pitch + damping,
        damping_J=damping,
        energy_error_J=0 * t,
        generalized_pitch_Nm=moment,
        generalized_plunge_J=f,
        plunge_work_J=plunge,
        pitch_work_J=pitch,
        elastic_work_J=flex,
    )
    if rotating:
        d["work_quadrature_gap_J"] = 0.25 * damping
    return c, d


@pytest.mark.parametrize("rotating", [False, True])
def test_work_by_coordinate_from_measured_forces(rotating):
    c, d = record(rotating)
    out = mechanics(d, c, 0.30)
    budget = out["budget"]
    start = 0.3 - c.dt
    assert_allclose(budget["start_J"], 0.55 * start**2)
    assert_allclose(budget["difference_J"], 0.55 * (1 - start**2))
    assert_allclose(budget["pitch_J"], 0.3 * (1 - start**2))
    assert_allclose(budget["plunge_J"], 0.25 * (1 - start**2))
    assert budget["energy_rate_per_s"] > 0
    assert budget["peak_balance_J"] < 1e-14
    assert budget["relative_work_defect"] < 1e-12
    assert len(out["history"]) == 70
    if rotating:
        assert budget["quadrature_J"] == pytest.approx(0.25 * budget["damping_J"])
    assert_allclose(
        integrate(np.array([1.0, 4.0, 2.0]), np.array([2.0, 3.0, -1.0])), [1.0, 7.5, -2.0]
    )


@pytest.mark.parametrize(
    "key",
    [
        "pitch_deg",
        "generalized_plunge_J",
        "energy_error_J",
        "elastic_work_J",
        "step",
        "inlet_m_s",
        "ratio",
    ],
)
def test_bad_trajectory_cannot_pass_balance(key):
    c, d = record()
    d[key][1234] += 3
    with pytest.raises(ValueError):
        mechanics(d, c, 0.30)


def test_pulse_scaling_returns_separate_windows():
    _, d = record()
    trial = {k: (x if k == "time_s" else 0.1 * x) for k, x in d.items()}
    a = scaling(d, trial, 0.1)
    assert a["signals"]["pitch_deg"]["post"]["relative_l2"] == 0
    trial["pitch_deg"][-400:] *= 2
    b = scaling(d, trial, 0.1)
    assert b["signals"]["pitch_deg"]["first"]["rms_ratio"] == 1
    assert b["signals"]["pitch_deg"]["last"]["rms_ratio"] == 2
    with pytest.raises(ValueError, match="proportional"):
        scaling(d, trial, 0.15)
    with pytest.raises(ValueError, match="clocks"):
        scaling(d, dict(trial, time_s=trial["time_s"] + 0.01), 0.1)


def test_study_rejects_renamed_changed_or_unfinished_inputs(tmp_path):
    k = "rec-rad-spring-6-16"
    with pytest.raises(ValueError, match="generated"):
        collect(tmp_path, ["../" + k])
    p = tmp_path / k
    p.mkdir()
    cfg = matrix([16], [6], 1)[k]
    (p / "case.json").write_text(json.dumps(dict(cfg, cs=0)))
    (p / "status.json").write_text(json.dumps(dict(status="running", samples=12)))
    with pytest.raises(ValueError, match="inputs differ"):
        collect(tmp_path, [k])
    (p / "case.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="incomplete"):
        collect(tmp_path, [k])


def test_no_zero_crossing_reported_across_failed_speed():
    from tools.free_wing import valid_intervals

    def response(u):
        return dict(
            direction="growth" if u > 5 else "decay",
            speed_m_s=u,
            windows=dict(full=dict(pitch=dict(frequency_Hz=15, growth_per_s=u - 5))),
        )

    assert valid_intervals([response(4), response(6)], [5]) == []
    assert valid_intervals([response(4), response(6)], [7])[0]["secant_m_s"] == 5


def test_regenerate_inputs_by_digest(tmp_path):
    from terra.output import save_json, sha256
    from tools.free_wing import restore

    tag = "rec-rad-spring-5.5-24"
    name = tag + "-one"
    cfg = matrix([24], [5.5], 1)[tag]
    src = tmp_path / "case.json"
    save_json(src, cfg)
    record = {"hashes": {"case.json": sha256(src)}}
    s = dict(inputs={name: cfg}, runs={name: record}, failed={})
    restore(s, tmp_path / "new")
    assert (tmp_path / "new" / (name + ".json")).read_bytes() == src.read_bytes()
    with pytest.raises(ValueError, match="unexpected"):
        restore(
            dict(inputs={"../" + name: cfg}, runs={"../" + name: record}, failed={}),
            tmp_path / "more",
        )
    record["hashes"]["case.json"] = "0" * 64
    with pytest.raises(ValueError, match="hash"):
        restore(s, tmp_path / "again")
