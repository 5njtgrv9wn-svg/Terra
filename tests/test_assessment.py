"""A completed integration can fail a numerical check or miss an experimental value."""

import json
from pathlib import Path

import pytest

from terra.assessment import assess, markdown
from terra.cli import main
from terra.output import sha256

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/results/verification.json"


def saved():
    return json.loads(ARCHIVE.read_text())["comparisons"]


def test_numerical_checks_distinct_from_model_agreement():
    d = saved()
    report = assess(d)
    assert report["checks_passed"]
    assert len(report["checks"]) == 11 and len(report["shear"]) == 9
    assert len([r for r in report["comparisons"] if r["comparison"] == "Experiment"]) == 7
    assert "Two fluids" in markdown(report)
    d["agard"]["meshes"][-1]["hz"][0] *= 3
    d["flutter"]["wing_II"]["theodorsen"]["speed"] *= 3
    d["sandwich"][-1]["inside"]["traction_error"] = 2
    report = assess(d)
    assert report["checks_passed"] and "200.000%" in markdown(report)
    changes = [r for r in report["comparisons"] if abs(r["relative_error"]) > 1.0]
    assert [r["quantity"] for r in changes] == ["Wing II, neutral speed", "AGARD 445.6, dry mode 1"]
    for k in ("shear", "sandwich", "agard"):
        d.pop(k)
    base = assess(d)
    assert not base["shear"] and len(base["checks"]) == 9
    assert "AGARD 445.6" not in markdown(base)


@pytest.mark.parametrize("kind", ["lame", "progress", "ring", "residual", "two_fluids"])
def test_boundaries_and_nonmonotonicity(kind):
    d = saved()
    if kind == "lame":
        for row, v in zip(d["lame"], [0.08, 0.04, 0.02, 0.01]):
            row["hoop_L2"] = v
    elif kind == "progress":
        d["lame"][0]["ur_L2"] = d["lame"][1]["ur_L2"]
    elif kind == "ring":
        d["ring_time"][1]["relative_energy_error"] = 1e-6
    elif kind == "residual":
        d["ring_mesh"][0]["max_ratio"] = 1.0004
    else:
        d["sandwich"][0]["max_ratio"] = 1.002
    report = assess(d)
    assert not report["checks_passed"]
    assert markdown(report).count("Missed") == 1


def test_reject_missing_levels_and_nonfinite_statistics():
    d = saved()
    d["ring_time"].pop(1)
    with pytest.raises(ValueError, match="levels"):
        assess(d)
    d = saved()
    d["shear"][0]["max_ratio"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        assess(d)
    d = saved()
    del d["shear"]
    with pytest.raises(ValueError, match="both"):
        assess(d)


@pytest.mark.parametrize("strict,exit_code", [(True, 2), (False, 0)])
def test_exit_code_keeps_original_history_and_report(tmp_path, monkeypatch, strict, exit_code):
    from terra import benchmark

    data = saved()
    for k in ("shear", "sandwich", "agard"):
        data.pop(k)
    data["ring_time"][1]["displacement_error"] = 1.0
    monkeypatch.setattr(benchmark, "benchmark", lambda agard: data)
    folder = tmp_path / "results"
    args = ["validate", "--out", str(folder)]
    assert main(args + (["--strict"] if strict else [])) == exit_code
    assert json.loads((folder / "status.json").read_text())["status"] == "complete"
    result = json.loads((folder / "assessment.json").read_text())
    assert not result["checks_passed"]
    assert result["comparisons_sha256"] == sha256(folder / "comparisons.json")
    assert (folder / "report.md").read_text() == markdown(result)
