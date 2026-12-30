"""Check that the recovery audit cannot silently substitute a changed run."""

import csv
import json

import pytest

from terra.link_retry import MAX_GAP_DX
from terra.output import save_json
from tools.replay_events import audit, prepare


def history(path, rows):
    with (path / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def event(tmp_path):
    a, b = tmp_path / "replay-original", tmp_path / "recovered-original"
    a.mkdir()
    b.mkdir()
    cfg = {"steps": 2, "controls": {"max_iter": 4}}
    save_json(a / "case.json", cfg)
    save_json(b / "case.json", dict(cfg, link_retry=True))
    failed = [
        dict(iteration=j + 1, ratio=50.0, regions={"outer": {"u_m": float(5 - j)}})
        for j in range(4)
    ]
    save_json(
        a / "status.json",
        dict(status="failed", samples=1, exception="ConvergenceError", failed_iterations=failed),
    )
    save_json(b / "status.json", dict(status="complete", samples=2))
    for folder in a, b:
        save_json(folder / "metadata.json", dict(astra={"dx": 0.02}, cells=4))
    save_json(
        b / "summary.json",
        dict(
            retried_steps=1,
            discarded_trials=4,
            max_geometry_gap_dx=1e-6,
            max_location_work_bound_J=1e-9,
            max_moment_defect_Nm=1e-10,
        ),
    )
    h = dict(step=1, iterations=2, ratio=0.5, coupling_power_gap_W=1e-11)
    history(a, [h])
    first = dict(
        h, discarded_trials=0, geometry_gap_dx=0, location_work_bound_J=0, moment_defect_Nm=0
    )
    last = dict(
        first,
        step=2,
        discarded_trials=4,
        geometry_gap_dx=1e-6,
        location_work_bound_J=1e-9,
        moment_defect_Nm=1e-10,
    )
    history(b, [first, last])
    record = dict(
        step=2,
        accepted=True,
        rejected=failed,
        signatures=[dict(links=i) for i in [4, 5, 4, 4]],
        rejected_iterations=4,
        selected_iteration=4,
        gap_limit_dx=MAX_GAP_DX,
        retry_iterations=2,
        retry_ratio=0.5,
        power_defect_W=1e-11,
        geometry_gap_dx=1e-6,
        location_work_bound_J=1e-9,
        moment_defect_Nm=1e-10,
    )
    save_json(b / "retry-00000002.json", record)
    return a, b, cfg


def test_replayed_prefix_and_failed_history(event, tmp_path):
    a, b, cfg = event
    result = audit(a, b, cfg)
    assert result["max_gap_m"] == pytest.approx(2e-8)
    assert result["retries"] == 1 and result["identical_steps"] == 1
    assert "Existing" in prepare(tmp_path, tmp_path, a, cfg, [])
    history(a, [dict(step=1, iterations=3, ratio=0.5, coupling_power_gap_W=1e-11)])
    with pytest.raises(ValueError, match="before"):
        audit(a, b, cfg)


@pytest.mark.parametrize("change", ["class", "u", "log", "trials"])
def test_tampering_fails(event, change):
    a, b, cfg = event
    p = b / "retry-00000002.json"
    row = json.loads(p.read_text())
    if change == "class":
        row["signatures"] = [dict(links=i) for i in [4, 5, 5, 5]]
    elif change == "u":
        row["geometry_gap_dx"] = 1.01 * MAX_GAP_DX
    elif change == "log":
        row["selected_iteration"] = 2
    else:
        row["rejected"][0]["ratio"] = 0.8
    save_json(p, row)
    with pytest.raises(ValueError):
        audit(a, b, cfg)


def test_mount_report_needs_original_and_all_rejected_trials(event):
    from tools.sharp_mount import resolve

    a, b, cfg = event
    actual, report, failure = resolve(a.parent, a.name, cfg)
    assert actual == b and report["identical_steps"] == failure["samples"] == 1
    with pytest.raises(ValueError, match="strict input"):
        resolve(a.parent, a.name, dict(cfg, link_retry=True))
    b.rename(a.parent / "different")
    actual, report, failure = resolve(a.parent, a.name, cfg)
    assert actual is None and report is None and failure["samples"] == 1


def test_partial_refinement_levels_remain_distinct():
    from tools.sharp_mount import schedule

    assert schedule([16, 24], [6, 9], [("32", "9"), ("24", "8")]) == {
        16: [6, 9],
        24: [6, 9, 8],
        32: [9],
    }
    for item in (("16", "6.0"), ("32", "nan"), ("32", "inf"), ("0", "7")):
        with pytest.raises(ValueError):
            schedule([16], [6, 9], [item])
