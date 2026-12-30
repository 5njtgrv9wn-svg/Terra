"""Independent coupled reanalysis must agree with the decision to change shape."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute, main, read_case
from terra.layup import clamped_wing
from terra.output import save_json, sha256
from terra.reshape import _decide, _options, _state, _wing
from terra.viewer import _expand, write_viewer

CASES = Path(__file__).resolve().parents[1] / "cases"


def sample():
    wing = read_case(CASES / "wing-small.json")
    wing.update(
        steps=120,
        threads=1,
        ramp_steps=40,
        snapshots=7,
        shape=[6, 8, 4],
        modes=4,
        track_extrema=True,
    )
    design = read_case(CASES / "wing-shape.json")
    return dict(kind="wing-reshape", wing=wing, design=design, cycles=2)


def _read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize(
    "edit,match",
    [
        ({"kind": "wing-design"}, "wing-shape"),
        ({"unknown": 0}, "unknown"),
        ({"first_step": True}, "first_step"),
        ({"first_step": 121}, "first_step"),
        ({"objective": "lift_N"}, "objective"),
        ({"backtracks": 1.2}, "backtracks"),
        ({"backtracks": -1}, "backtracks"),
        ({"max_tip_ratio": False}, "max_tip_ratio"),
        ({"min_lift_ratio": 0}, "min_lift_ratio"),
        ({"max_stress_ratio": float("inf")}, "max_stress_ratio"),
        ({"redistribution": None}, "redistribution"),
        ({"redistribution": {"mvoe": 0}}, "redistribution"),
        ({"redistribution": {"lower": 1.01}}, "bounds"),
        ({"include_global_peak": 1}, "include_global_peak"),
    ],
)
def test_invalid_before_flow(edit, match):
    cfg = sample()
    with pytest.raises(ValueError, match=match):
        _options(_wing(cfg["wing"]), dict(cfg["design"], **edit), 1)


def test_design_case_preflights_and_checks_objective(tmp_path):
    q = sample()
    with pytest.raises(ValueError, match="cycles"):
        execute(dict(q, cycles=False), tmp_path / "bad")
    q["wing"]["track_extrema"] = False
    q["design"]["include_global_peak"] = False
    with pytest.raises(ValueError, match="track_extrema"):
        execute(q, tmp_path / "stress")
    assert not (tmp_path / "stress" / "flow-000").exists()
    q["design"].pop("max_stress_ratio")
    q["design"]["objective"] = "peak_stress_Pa"
    with pytest.raises(ValueError, match="track_extrema"):
        execute(q, tmp_path / "peak")
    c = _wing(read_case(CASES / "wing-shape-flight.json"))
    opt = _options(c, read_case(CASES / "wing-shape.json"), 3)
    assert opt.first == c.steps // 2 + 1
    base = dict(compliance_J=0.15, peak_tip_m=0.1, peak_stress_Pa=100, mean_lift_N=5.0)
    prior = dict(base, compliance_J=0.12, peak_tip_m=0.08, peak_stress_Pa=90.0, mean_lift_N=6)
    trial = dict(prior, compliance_J=0.115, peak_tip_m=0.101, peak_stress_Pa=102, mean_lift_N=4.8)
    assert _decide(opt, base, prior, trial) == []
    assert set(
        _decide(
            opt,
            base,
            prior,
            dict(trial, compliance_J=0.12, peak_tip_m=0.106, peak_stress_Pa=107, mean_lift_N=4.5),
        )
    ) == {"compliance_J", "max_tip_ratio", "max_stress_ratio", "min_lift_ratio"}


def test_viewer_only_expands_numbered_children(tmp_path):
    save_json(tmp_path / "case.json", sample())
    save_json(tmp_path / "status.json", {"status": "complete"})
    (tmp_path / "flow-000").mkdir()
    attempts = [
        dict(accepted=0, cycle=1, backtrack=0),
        dict(accepted=1, cycle=1, backtrack=1, flow="/tmp/untrusted"),
    ]
    save_json(tmp_path / "summary.json", dict(attempts=attempts))
    assert list(_expand([tmp_path])) == [tmp_path / "flow-000", tmp_path / "flow-001-01"]
    attempts[1]["backtrack"] = "../../"
    save_json(tmp_path / "summary.json", dict(attempts=attempts))
    with pytest.raises(ValueError, match="invalid"):
        list(_expand([tmp_path]))


@pytest.mark.astra
def test_dry_improvement_does_not_override_fresh_coupled_loads(tmp_path):
    pytest.importorskip("astra_les")
    cfg = sample()
    path = tmp_path / "compliance"
    info = execute(cfg, path)
    from tools.shape_study import audit

    checked = audit(path)
    assert not any(r["accepted"] for r in checked["records"][1:])
    assert info["completed_cycles"] == 0
    assert info["stop_reason"] == "no_acceptable_trial"
    assert info["final_flow"] == "flow-000"
    assert read_case(path / "final-wing.json") == cfg["wing"]
    assert info["initial"] == info["final"]
    assert [r["fraction"] for r in info["attempts"]] == [1.0, 0.5]
    assert list(_expand([path])) == [path / "flow-000"]
    for row in info["attempts"]:
        assert row["failed_checks"] == ["compliance_J"]
        assert row["frozen_compliance_J"] < row["prior_compliance_J"] < row["compliance_J"]
        assert row["moved_kg"] > 0 and row["load_change_relative"] > 0
        assert row["mass_kg"] == pytest.approx(info["initial"]["mass_kg"], rel=1e-11)
        assert sha256(path / row["flow"] / "fields.npz") == row["fields_sha256"]
    # The exact same shape passes a different engineering objective.
    cfg["design"]["objective"] = "peak_tip_m"
    a, b = tmp_path / "wing.json", tmp_path / "options.json"
    save_json(a, cfg["wing"])
    save_json(b, cfg["design"])
    src = path / "flow-000"
    out = tmp_path / "tip"
    assert (
        main(["reshape", str(a), str(b), "--source", str(src), "--out", str(out), "--cycles", "2"])
        == 0
    )
    result = _read(out / "summary.json")
    with pytest.raises(ValueError, match="source"):
        audit(out)
    checked = audit(out, src)
    assert checked["completed_cycles"] == 2
    assert max(r["virtual_work_relative"] for r in checked["records"]) < 1e-8
    assert all(r["accepted"] for r in checked["records"])
    assert result["completed_cycles"] == 2
    assert list(_expand([out])) == [out / "flow-001-00", out / "flow-002-00"]
    proposal = _read(out / "proposal-002.json")
    first, second = result["attempts"]
    assert first["source_flow"] is None and second["source_flow"] == first["flow"]
    assert proposal["before"] == first["section_thickness_scale"]
    assert proposal["history_sha256"] == first["history_sha256"]
    assert result["initial"]["peak_tip_m"] > first["peak_tip_m"] > second["peak_tip_m"]
    assert result["total_moved_kg"] == pytest.approx(first["moved_kg"] + second["moved_kg"])
    final = read_case(out / "final-wing.json")
    assert final == read_case(out / result["final_flow"] / "case.json")
    assert final["section_thickness_scale"] == second["section_thickness_scale"]
    case = _wing(final)
    solid = clamped_wing(case, case.structural_geometry)
    with np.load(out / result["final_flow"] / "fields.npz") as d:
        assert np.array_equal(d["points"], solid.points)
        f = d["force"][d["step"] > case.steps // 2]
        direct = np.mean([(load * solid.static(load)).sum() for load in f])
        assert direct == pytest.approx(second["compliance_J"], rel=1e-11)
    write_viewer([src, out], tmp_path / "check.html", section_forces=True, at_peak=True)
    assert (tmp_path / "check.html").stat().st_size > 10000
    pinned = dict(cfg["design"], redistribution=dict(fixed=list(range(9))))
    still = execute(dict(cfg, design=pinned), tmp_path / "still", source=src)
    assert still["completed_cycles"] == 0 and not still["attempts"]
    assert still["final_flow"] is None
    assert still["stop_reason"] == "stationary"
    assert read_case(tmp_path / "still" / "final-wing.json") == cfg["wing"]
    assert len(audit(tmp_path / "still", src)["records"]) == 1
    decision = out / "decision-002-00.json"
    save_json(decision, dict(_read(decision), accepted=0))
    with pytest.raises(ValueError, match="decision"):
        audit(out, src)
    # A reused history must have the same case, material, time grid and solver.
    c = _wing(cfg["wing"])
    opt = _options(c, cfg["design"], 1)
    with pytest.raises(ValueError, match="same wing"):
        _state(dict(cfg["wing"], alpha_deg=2), src, opt)
    for filename, name, value, pattern in [
        ("metadata", "restart_step", 1, "uncut"),
        ("metadata", "structural_mass_kg", 1, "mass"),
        ("metadata", "astra_sha256", {}, "ASTRA"),
        ("summary", "max_ratio", 1.1, "convergence"),
        ("summary", "stress_step", 0, "stress peak"),
    ]:
        file = src / (filename + ".json")
        original = _read(file)
        save_json(file, dict(original, **{name: value}))
        with pytest.raises(ValueError, match=pattern):
            _state(cfg["wing"], src, opt)
        save_json(file, original)


@pytest.mark.astra
@pytest.mark.parametrize("filled", [True, False])
def test_sharp_wing_reassembles_two_chambers_and_detects_force_mismatch(tmp_path, filled):
    pytest.importorskip("astra_les")
    cfg = sample()
    q = cfg["wing"]
    q.update(
        wall="sharp",
        displaced_mass=False,
        link_retry=True,
        cells_per_chord=12,
        steps=25,
        ramp_steps=15,
        modes=0,
        pockets=[
            dict(
                name="front",
                cells=[[1, 2, 1], [3, 6, 3]],
                rho_kg_m3=1.2,
                sound_m_s=343.0,
                initial_Pa=60.0,
            ),
            dict(
                name="aft",
                cells=[[4, 2, 1], [5, 6, 3]],
                rho_kg_m3=1.2,
                sound_m_s=343.0,
                initial_Pa=-30.0,
            ),
        ],
    )
    if not filled:
        for p in q["pockets"]:
            p.update(filled=False, initial_Pa=0.0)
    opt = dict(kind="wing-shape", include_global_peak=True)
    out = tmp_path / "chambers"
    info = execute(dict(cfg, cycles=1, design=opt), out)
    assert len(info["attempts"]) == 1
    from tools.shape_study import audit

    report = audit(out)
    assert len(report["records"][-1]["chambers"]) == (2 if filled else 0)
    trial = info["attempts"][0]
    assert 0 < trial["max_ratio"] <= 1.0
    assert trial["global_peak"]["step"] == trial["stress_step"]
    assert trial["mass_kg"] == pytest.approx(info["initial"]["mass_kg"], rel=1e-11)
    if not filled:
        assert not (out / trial["flow"] / "pocket-front.npz").exists()
        return
    for name in ("front", "aft"):
        with (
            np.load(out / "flow-000" / f"pocket-{name}.npz") as a,
            np.load(out / trial["flow"] / f"pocket-{name}.npz") as b,
        ):
            assert np.array_equal(a["step"], b["step"])
            assert not np.array_equal(a["points"], b["points"])
            assert not np.array_equal(a["force"], b["force"])
    src = out / "flow-000"
    pocket = src / "pocket-aft.npz"
    with np.load(pocket) as data:
        changed = dict(data)
    # An added couple keeps the resultant but violates nodal equilibrium.
    changed["force"][0, :2, 1] += [1e-5, -1e-5]
    np.savez_compressed(pocket, **changed)
    with pytest.raises(ValueError, match="total loads"):
        _state(q, src, _options(_wing(q), opt, 1))


@pytest.mark.astra
def test_untracked_run_preserves_snapshot_scope(tmp_path):
    pytest.importorskip("astra_les")
    cfg = sample()
    cfg["wing"].update(track_extrema=False, steps=30, ramp_steps=15)
    cfg["design"] = dict(kind="wing-shape", objective="peak_tip_m")
    info = execute(dict(cfg, cycles=1), tmp_path / "study")
    assert info["initial"]["stress_samples"] == 7
    assert info["attempts"][0]["global_peak"] is None
    assert _read(tmp_path / "study" / "metadata.json")["stress_scope"] == "saved snapshots"
