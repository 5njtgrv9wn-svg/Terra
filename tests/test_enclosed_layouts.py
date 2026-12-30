"""Check the support search on the static three-fluid example."""

import json

import pytest

from tools.enclosed_layouts import CASES, FLOOR, layouts, select


def test_controlled_support_variation():
    cases = dict(layouts())
    assert len(cases) == 10
    assert cases["s8s10r13"] == json.loads((CASES / "wing-enclosed-design.json").read_text())
    for row in cases.values():
        assert {k: v for k, v in row.items() if k not in ("spars", "ribs")} == cases["old"]


def test_minimize_compliance_subject_to_both_screening_loads():
    def example(cost, uniform, sampled):
        return dict(
            compliance_J=cost,
            uniform={"minimum": {"ratio": uniform}},
            static={"minimum": {"ratio": sampled}},
        )

    rejected = {"a": example(1, FLOOR, -1), "b": example(0.5, 0.94, 1)}
    with pytest.raises(ValueError, match="no screened candidate"):
        select(rejected)
    candidates = dict(rejected, c=example(3, 1, 1), d=example(2, FLOOR, FLOOR))
    assert select(candidates) == "d"


def test_recorded_rejection_and_chosen_mesh_agree():
    data = json.loads((CASES.parent / "docs" / "studies" / "enclosed-layouts.json").read_text())
    assert data["minimum_ratio"] == FLOOR
    assert data["selected"] == select(data["rows"]) == "s8s10r13"
    assert data["replay_checked"]
    assert data["over_budget_example_fraction"] > 0.76
    for key, config in layouts():
        row = data["rows"][key]
        assert row["volume_fraction"] <= config["design"]["volume_fraction"]
        assert row["design"] == config
        assert row["design_loads"] == 64 and row["saved_loads"] == 81
        assert row["cells"] == sum(map(sum, row["layers"]))
    rejected = data["unsupported"]
    assert 0 < rejected["last_separation_ratio"] < 0.001
    assert rejected["accepted_steps"] < data["rows"]["old"]["static"]["first_nonpositive_step"]
    ijk = data["rows"]["old"]["static"]["minimum"]["lower_ijk"]
    assert str(tuple(ijk)) in rejected["trial_failure"]
