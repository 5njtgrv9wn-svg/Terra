"""Check subcycled far-field integration, wall loads and coherent restart."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute
from terra.study import estimate
from terra.viewer import model


def small():
    path = Path(__file__).parents[1] / "cases" / "wing-small.json"
    config = json.loads(path.read_text())
    config.update(
        steps=12,
        snapshots=3,
        threads=1,
        ramp_steps=8,
        checkpoint_every=5,
        clearance=[2.5, 3.5, 1.0, 2.5],
        fine_box=[[6, 0, 6], [44, 31, 34]],
    )
    return config


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["diffuse", "sharp"])
def test_fine_box_observations_and_split_restart(tmp_path, wall):
    pytest.importorskip("refined_les")
    c = small()
    if wall == "sharp":
        c.update(wall=wall, displaced_mass=False)
    plan = estimate(c)
    assert tuple(plan["local_shape"]) == (39, 32, 29)
    assert tuple(plan["outer_shape"]) == (29, 16, 20)
    assert plan["lattice_updates"] == 39 * 32 * 29 * 12 + 29 * 16 * 20 * 6
    base, head, tail = [tmp_path / s for s in ("all", "prefix", "rest")]
    execute(c, base)
    execute(dict(c, steps=5), head)
    execute(c, tail, restart=head / "restart")
    meta = json.loads((base / "metadata.json").read_text())
    assert "refined_les.py" in meta["astra_sha256"]
    assert meta["astra"]["fine_box"] == c["fine_box"]
    assert json.loads((tail / "summary.json").read_text())["grid_synchronizations"] == 4
    with (base / "history.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(int(r["grid_sync"]) == int(int(r["step"]) % 2 == 0) for r in rows)
    assert all(float(r["grid_pressure_rms_Pa"]) == 0 for r in rows[::2])
    assert any(float(r["grid_pressure_rms_Pa"]) > 0 for r in rows[1::2])
    assert model(base)["flow"]["fields"][0]["values"]["shape"] == [3, 57, 40]
    with np.load(base / "fields.npz") as a, np.load(tail / "fields.npz") as b:
        for key in ("u", "v", "force", "vorticity_y", "pressure", "nu_sgs"):
            np.testing.assert_array_equal(a[key][-1], b[key][-1])
    with pytest.raises(ValueError, match="incompatible"):
        execute(
            dict(c, fine_box=[[4, 0, 6], [44, 31, 34]]),
            tmp_path / "other",
            restart=head / "restart",
        )
    with pytest.raises(ValueError, match="pilot"):
        estimate(dict(c, fine_box=None), head)


@pytest.mark.astra
def test_grid_guards(tmp_path):
    pytest.importorskip("refined_les")
    cfg = small()
    with pytest.raises(ValueError, match="integer"):
        estimate(dict(cfg, fine_box=[[True, 0, 6], [44, 31, 34]]))
    with pytest.raises(ValueError, match="even"):
        estimate(dict(cfg, fine_box=[[5, 0, 6], [44, 31, 34]]))
    with pytest.raises(ValueError, match="wall"):
        execute(dict(cfg, fine_box=[[14, 0, 6], [44, 31, 34]]), tmp_path / "close")


def test_study_extent_and_input_guards():
    from tools.fine_box import candidates

    config = json.loads((Path(__file__).parents[1] / "cases/wing.json").read_text())
    cases = candidates(config, threads=1)
    assert cases["refined"]["fine_box"] == [[10, 4, 8], [68, 58, 38]]
    assert "fine_box" not in config and "fine_box" not in cases["uniform"]
    assert cases["pilot-refined"]["steps"] == 100
    assert cases["pilot-refined"]["checkpoint_every"] == 0
    assert cases["pilot-refined"]["threads"] == 1
    with pytest.raises(ValueError, match="uniform"):
        candidates(cases["refined"])
    with pytest.raises(ValueError, match="pilot"):
        candidates(config, pilot=1)
    with pytest.raises(ValueError, match="geometry"):
        candidates(dict(config, span_m=0.64))


@pytest.mark.astra
def test_uniform_refined_comparison_requires_matching_commands_and_flux(tmp_path):
    pytest.importorskip("refined_les")
    from tools.refined_pair import paired

    c = small()
    base = dict(c)
    del base["fine_box"]
    a, b = tmp_path / "uniform", tmp_path / "refined"
    execute(base, a)
    execute(c, b)
    report = paired(a, b)
    assert report["refined"]["astra"]["fine_box"] == c["fine_box"]
    assert report["grid"]["grid_pressure_rms_Pa"]["peak"] > 0
    assert not report["gust_comparison"]  # only a fraction of one period
    with pytest.raises(ValueError, match="no separate failure"):
        paired(a, b, strict_refined=a)
    record = b / "case.json"
    record.write_text(json.dumps(dict(c, link_retry=True)))
    with pytest.raises(ValueError, match="strict failure"):
        paired(a, b)
    with pytest.raises(ValueError, match="rejected coupling"):
        paired(a, b, strict_refined=a)
    record.write_text(json.dumps(c))
    file = a / "case.json"
    file.write_text(json.dumps(dict(base, speed_m_s=1.0)))
    with pytest.raises(ValueError, match="unmatched case"):
        paired(a, b)
    file.write_text(json.dumps(base))
    source = b / "history.csv"
    data = source.read_text()
    source.write_text(data.replace("grid_flux_y_Ns", "omitted"))
    with pytest.raises(ValueError, match="missing flux"):
        paired(a, b)


def test_hinge_budget_uses_increments_and_leaves_prescribed_defects_undefined(tmp_path):
    from tools.refined_pair import record

    cfg = {"kind": "pitch", "steps": 4}
    for name, value in (
        ("case", cfg),
        ("summary", {}),
        ("metadata", {"astra": {"shape": [7, 2, 4], "dt": 0.5}, "astra_sha256": {}}),
        ("status", {"status": "complete", "samples": 4, "elapsed_s": 1}),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    text = (
        "step,time_s,iterations,work_J,damping_J,energy_error_J,power_defect_W\n"
        "1,0.5,0,2,1,,\n2,1.0,0,6,4,,\n3,1.5,3,4,7,0,0\n4,2.0,4,9,9,0,0\n"
    )
    (tmp_path / "history.csv").write_text(text)
    data, _ = record(tmp_path)
    assert "energy_error_J" not in data
    np.testing.assert_array_equal(data["work_J"], [2, 4, -2, 5])
    np.testing.assert_array_equal(data["damping_J"], [1, 3, 3, 2])
    (tmp_path / "history.csv").write_text(text.replace("3,4,7,0,0", "3,4,7,,"))
    with pytest.raises(ValueError):
        record(tmp_path)
