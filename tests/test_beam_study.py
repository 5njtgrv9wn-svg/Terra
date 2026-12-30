"""Generate the measured-wing family and check the post-forcing diagnostics."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.beam_wing import BeamDynamics, beam_case
from terra.cli import execute
from terra.study import estimate
from tools.beam_replay import _record
from tools.beam_study import _fit, _test_specimen, case, collect, frames, generate, history, window


def test_matched_inputs_and_closed_pulse(tmp_path):
    target = tmp_path / "inputs"
    generate(target, ("roma", "sharp", "bao5"), [90, 100, 110], [16, 24])
    assert len(list(target.glob("*.json"))) == 36
    seed = Path(__file__).parents[1] / "cases/beam-wing.json"
    assert json.loads(seed.read_text()) == case("roma")
    for path in target.glob("cantilever-*.json"):
        d = json.loads(path.read_text())
        plan = estimate(d)
        d.pop("kind")
        c = beam_case(d)[0]
        _test_specimen(c)
        assert abs(plan["duration_s"] - 1.5) < plan["dt_s"] * 0.5
        assert plan["gust_cutoff_s"] == 0.125
        assert abs(plan["dt_s"] * c.ramp_steps - 0.04) <= 0.5 * plan["dt_s"]
    with pytest.raises(ValueError, match="supported"):
        case("roma", control="impulse")
    with pytest.raises(ValueError):
        case("sharp", level=4)
    assert case("sharp", control="halfdt")["steps"] == 2 * case("sharp")["steps"]
    assert case("roma", control="small") == dict(case("roma"), gust_amplitude_m_s=0.0002)
    for key, ref in (("rotating", "one"), ("rotating-small", "small")):
        assert case("roma", control=key) == dict(case("roma", control=ref), beam_motion="rotating")
    altered = case("sharp")
    altered.pop("kind")
    altered["beam"]["radius"] *= 1.1
    with pytest.raises(ValueError, match="aft-mass"):
        _test_specimen(beam_case(altered)[0])


def test_fit_and_work_with_coupled_oscillators():
    t = np.linspace(0, 1.5, 3001)
    omega = 2 * np.pi * 7.2
    q = np.stack((0.2 * np.cos(omega * t), 0.1 * np.sin(omega * t)), axis=1)
    v = np.stack((-0.2 * omega * np.sin(omega * t), 0.1 * omega * np.cos(omega * t)), axis=1)
    history = dict(
        time_s=t[1:],
        **{
            name: q[1:, i % 2]
            for i, name in enumerate(
                (
                    "tip_axis_z_m",
                    "twist_deg",
                    "clamp_flexure_Nm",
                    "clamp_torsion_Nm",
                    "tip_z_m",
                    "CL",
                    "CD",
                    "upstream_z_m_s",
                )
            )
        },
    )
    rec = dict(
        t=t,
        q=q,
        qv=v,
        qa=-(omega**2) * q,
        Q=np.zeros_like(q),
        dry_M=np.eye(2),
        M_displaced=np.zeros((2, 2)),
        K=omega**2 * np.eye(2),
        C=np.zeros((2, 2)),
    )
    result = window(history, rec, 0.35, False)
    assert result["fits"]["twist_deg"]["descriptive"]
    assert result["fits"]["tip_z_m"]["growth_per_s"] == pytest.approx(0, abs=1e-8)
    assert result["work"]["raw"]["relative_balance_error"] < 1e-12
    assert result["modes"]["fits"][0]["oscillatory"][0]["frequency_Hz"] == pytest.approx(7.2)
    early = window(history, rec, 0.25, False, end=0.8)
    assert early["work"]["end_s"] == pytest.approx(0.8)
    assert early["work"]["steps"] == early["samples"] == 1101
    changed = np.exp(1.2 * t) * q[:, 0]
    assert _fit(t, changed)["growth_per_s"] == pytest.approx(1.2)
    assert not _fit(t, np.random.default_rng(35).normal(size=t.shape))["descriptive"]


@pytest.mark.astra
def test_projection_archive_and_history_guard(tmp_path):
    pytest.importorskip("astra_les")
    cfg = dict(
        case("sharp"),
        steps=24,
        ramp_steps=9,
        snapshots=7,
        cells_per_chord=10,
        shape=[10, 12, 2],
        clearance=[1, 1, 0.8, 1],
        gust_frequency_Hz=100.0,
    )
    root = tmp_path / "run"
    execute(cfg, root)
    with pytest.raises(ValueError, match="1.5 s"):
        collect([root])
    c, b, m, d, rec = _record(root)
    dyn = BeamDynamics(c, c.structural_geometry, b, m, d)
    h = history(root / "history.csv", c.steps)
    audit = frames(root, dyn, rec, h, c.dt)
    assert audit["frames"] == 7
    rec["Q"][-1, 0] += 0.01
    with pytest.raises(ValueError, match="projected load"):
        frames(root, dyn, rec, h, c.dt)
    with pytest.raises(ValueError, match="complete"):
        history(root / "history.csv", c.steps - 1)


def test_failed_run_retains_only_accepted_prefix(tmp_path):
    cfg = case("sharp")
    p = tmp_path / "failed"
    p.mkdir()
    fields = dict(
        kind="beam-wing",
        restart_step=0,
        mechanics="beam",
        source_sha256={"a": "b"},
        astra_sha256={"c": "d"},
    )
    status = dict(
        status="failed",
        samples=1,
        error="sharp-wall step outside low-Mach limits",
        exception="RuntimeError",
    )
    for key, d in (("case", cfg), ("metadata", fields), ("status", status)):
        (p / (key + ".json")).write_text(json.dumps(d))
    h = p / "history.csv"
    dt = 1.5 / 36400
    h.write_text(
        "step,time_s,ratio,iterations,kinetic_J,elastic_J,work_J,damping_J,energy_error_J,"
        "tip_z_m,twist_deg,max_rotation_rad\n"
        f"1,{dt},0.5,2,0.1,0.2,0.34,0.04,0.0,0.012,-0.4,0.007\n"
    )
    record = collect([p])["runs"][p.name]
    assert record["status"] == "failed" and record["reason"] == "fluid guard"
    assert record["accepted_steps"] == 1 and "windows" not in record
    assert record["peak_twist_deg"] == 0.4 and record["last_s"] == dt
    h.write_text(h.read_text().replace(",0.5,2,", ",1.2,2,"))
    with pytest.raises(ValueError, match="unconverged"):
        collect([p])
    (p / "status.json").write_text(json.dumps(dict(status, error="file missing")))
    with pytest.raises(ValueError, match="unrecognized"):
        collect([p])


def test_amplitude_change_uses_all_steps_without_phase_alignment():
    from tools.beam_study import amplification

    t = np.arange(1, 1501) * 0.001
    channels = (
        "tip_z_m",
        "tip_axis_z_m",
        "twist_deg",
        "clamp_torsion_Nm",
        "clamp_flexure_Nm",
        "CL",
    )
    x = {k: np.sin(2 * np.pi * 8 * t) for k in channels}
    y = {k: z * 0.01 for k, z in x.items()}
    y["CL"] = -y["CL"]
    r = amplification(dict(time_s=t, **x), dict(time_s=t, **y), 100)
    assert sum(w["samples"] for w in r["windows"]) == len(t)
    assert r["windows"][1]["start_s"] == pytest.approx(0.251)
    for w in r["windows"]:
        assert w["signals"]["twist_deg"]["relative_difference"] < 1e-14
        assert w["signals"]["CL"]["gain"] == pytest.approx(1)
        assert w["signals"]["CL"]["correlation"] == pytest.approx(-1)
        assert w["signals"]["CL"]["relative_difference"] == pytest.approx(2)
    with pytest.raises(ValueError, match="times"):
        amplification(dict(time_s=t, **x), dict(time_s=t + 0.001, **y), 100)


def test_plotted_pair_matches_original_input_and_extrema():
    from copy import deepcopy

    from tools.beam_example import CASE
    from tools.beam_plot import paired

    full = CASE.removesuffix("-small") + "-one"
    r = dict(
        status="complete",
        case=case("roma"),
        dt_s=1.5 / 36400,
        trace=dict(
            time_s=[1.5 / 36400, 1.5],
            twist_deg=[0, -2],
            tip_z_m=[0, 0.002],
            max_rotation_rad=[0, 0.04],
            mechanical_J=[0, 0.001],
        ),
        summary=dict(peak_twist_deg=2, peak_tip_m=0.002, max_rotation_rad=0.04),
        consistency=dict(peak_energy_J=0.001),
    )
    s = deepcopy(r)
    s["case"]["gust_amplitude_m_s"] = 0.0002
    audit = dict(runs={full: r, CASE: s}, pulse_comparisons={full + "/" + CASE: {"scale": 100.0}})
    paired(audit)
    s["trace"]["mechanical_J"][1] = 0.002
    with pytest.raises(ValueError, match="energy"):
        paired(audit)
    s["case"]["beam_shapes"] = 2
    with pytest.raises(ValueError, match="matched"):
        paired(audit)


def test_wall_event_accounting_and_prefix():
    from tools.beam_study import amplification, transitions

    t = np.arange(1, 16) * 0.1
    h = {
        k: np.ones_like(t)
        for k in (
            "CL",
            "CM",
            "tip_z_m",
            "twist_deg",
            "tip_axis_z_m",
            "clamp_flexure_Nm",
            "clamp_torsion_Nm",
            "work_J",
        )
    }
    events = np.zeros_like(t)
    events[3] = 1
    h.update(
        time_s=t, solid_sites=np.full_like(t, 4.0), covered_sites=events, uncovered_sites=events
    )
    h["CL"][3:] = 7.0
    h["CM"][6:] = 0.5
    other = {k: v / 100 for k, v in h.items()}
    other.update(
        time_s=t, solid_sites=h["solid_sites"], covered_sites=events * 0, uncovered_sites=events * 0
    )
    other["CL"][3:] = 0.01
    data = transitions(h)
    assert data["first_step"] == 4 and data["steps"] == 1
    assert data["CL"]["fraction_squared_jumps_on_steps"] == 1
    assert data["CL"]["coincident"] and not data["CM"]["coincident"]
    assert data["unsigned_work_fraction"] == pytest.approx(1 / 15)
    assert transitions(other)["first_step"] is None
    r = amplification(h, other, 100)
    assert r["before_site_changes"]["samples"] == 3
    assert r["before_site_changes"]["CL"] == 0
    with pytest.raises(ValueError, match="solid sites"):
        transitions(dict(h, uncovered_sites=events * 0))
    with pytest.raises(ValueError, match="counts"):
        transitions(dict(h, uncovered_sites=events * 0.5))
