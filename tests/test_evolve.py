"""Check a sequence of physical histories and binary wing reanalyses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute, main, read_case
from terra.evolve import _evaluate
from terra.mesh import skin
from terra.output import sha256
from terra.wing import WingCase


def sample():
    c = read_case(Path(__file__).parents[1] / "cases" / "wing-small.json")
    c.update(steps=100, threads=1, ramp_steps=40, snapshots=7, shape=[6, 8, 4], modes=4)
    d = dict(
        kind="wing-design",
        design=dict(volume_fraction=0.79, filter_radius_m=0.006, iterations=3),
    )
    return dict(kind="wing-evolution", wing=c, design=d, cycles=2)


def test_invalid_design_batch_rejected_before_les(tmp_path):
    config = sample()
    for n in (-2, True, 0):
        with pytest.raises(ValueError, match="cycles"):
            execute(dict(config, cycles=n), tmp_path / str(n))
    config["wing"]["mount"] = {}
    with pytest.raises(ValueError, match="clamped"):
        execute(config, tmp_path / "mount")
    config = sample()
    config["design"]["design"]["volume_fraction"] = 0.05
    with pytest.raises(ValueError):
        execute(config, tmp_path / "budget")
    assert not (tmp_path / "budget" / "flow-000").exists()


def test_reject_load_on_removed_node():
    cfg = sample()["wing"]
    cfg.pop("kind")
    c = WingCase(**cfg)
    mesh = c.structural_geometry
    selected = skin(mesh.shape)
    nodes = np.unique(mesh.cells[selected])
    loads = np.ones((1,) + mesh.points.shape)
    with pytest.raises(ValueError, match="loaded node"):
        _evaluate(c, mesh, selected, nodes, loads)


@pytest.mark.astra
def test_repeated_topology_uses_new_loads_and_rebuilds_matrices(tmp_path):
    pytest.importorskip("astra_les")
    cfg = sample()
    root = tmp_path / "study"
    info = execute(cfg, root)
    from tools.evolution_audit import audit

    report, render = audit(root)
    assert report["cells"] == 6 * 8 * 4
    assert len(report["cycles"]) == 2
    assert len(render["states"]) == 2
    assert report["cycles"][-1]["mass_kg"] == pytest.approx(info["final_mass_kg"])
    for r, step in zip(report["cycles"], info["history"]):
        assert len(r["removed_ids"]) == step["removed"]
        assert len(r["regrown_ids"]) == step["regrown"]
        assert 0.0 <= r["baseline_energy_fraction_removed"] <= 1.0
    one, two = info["history"]
    assert info["completed_cycles"] == 2
    assert one["removed"] > 0 and one["regrown"] == 0
    assert one["load_change_relative"] > 0
    assert one["mass_kg"] == pytest.approx(info["initial_mass_kg"] - one["removed_kg"])
    assert two["mass_kg"] == pytest.approx(one["mass_kg"] - two["removed_kg"] + two["regrown_kg"])
    assert two["prior_under_prior_loads_J"] == pytest.approx(one["new_under_updated_loads_J"])
    assert two["new_under_prior_loads_J"] < two["prior_under_prior_loads_J"]
    old = np.arange(np.prod(cfg["wing"]["shape"]))
    for i, row in enumerate((one, two), start=1):
        prev = root / f"flow-{i - 1:03d}"
        design = root / f"design-{i:03d}"
        flow = root / f"flow-{i:03d}"
        assert row["volume_fraction"] <= cfg["design"]["design"]["volume_fraction"]
        assert row["max_coupling_ratio"] <= 1.0
        assert read_case(flow / "case.json") == cfg["wing"]
        design_meta = json.loads((design / "metadata.json").read_text())
        assert design_meta["load_sha256"] == sha256(prev / "fields.npz")
        flow_meta = json.loads((flow / "metadata.json").read_text())
        assert flow_meta["design_sha256"] == sha256(design / "binary.npz")
        assert flow_meta["restart_step"] == 0
        with np.load(flow / "fields.npz") as data:
            stress = data["peak_von_mises"]
            t, j = np.unravel_index(stress.argmax(), stress.shape)
            assert row["peak_stress_Pa"] == row["snapshot_peak_stress_Pa"] == stress[t, j]
            assert row["stress_samples"] == len(stress)
            assert row["stress_step"] == data["step"][t]
            assert row["stress_cell_id"] == data["cell_ids"][j]
        with np.load(flow / "fields.npz") as f:
            ids = f["cell_ids"]
            assert np.isin(np.flatnonzero(skin(cfg["wing"]["shape"])), ids).all()
            assert len(np.setdiff1d(ids, old)) == row["regrown"]
            assert len(np.setdiff1d(old, ids)) == row["removed"]
            old = ids
    assert len(old) == two["cells"]
    assert two["regrown"] > 0
    from terra.viewer import _expand, write_viewer

    assert [p.name for p in _expand([root])] == [
        "flow-000",
        "design-001",
        "flow-001",
        "design-002",
        "flow-002",
    ]
    write_viewer([root], tmp_path / "history.html")
    assert "Wing with a cut interior" in (tmp_path / "history.html").read_text()

    # Reusing the initial history through the CLI gives the same cut.
    for k in ("wing", "design"):
        (tmp_path / k).write_text(json.dumps(cfg[k]))
    other = tmp_path / "repeat"
    assert (
        main(
            [
                "evolve",
                str(tmp_path / "wing"),
                str(tmp_path / "design"),
                "--cycles",
                "1",
                "--source",
                str(root / "flow-000"),
                "--out",
                str(other),
            ]
        )
        == 0
    )
    with (
        np.load(other / "design-001/binary.npz") as a,
        np.load(root / "design-001/binary.npz") as b,
    ):
        np.testing.assert_array_equal(a["cell_ids"], b["cell_ids"])
    with pytest.raises(ValueError, match="initial"):
        execute(cfg, tmp_path / "cut", source=root / "flow-001")
    cfg["wing"]["speed_m_s"] += 1
    with pytest.raises(ValueError, match="same wing case"):
        execute(cfg, tmp_path / "mismatch", source=root / "flow-000")


def test_check_enclosed_voids_and_solid_connectivity():
    from tools.evolution_audit import _topology

    shape = (5, 5, 5)
    ids = np.arange(125).reshape(shape)
    keep = np.ones(shape, dtype=bool)
    keep[1, 1, 1] = keep[3, 3, 3] = False
    volume = np.linspace(1, 3, 125)
    mask, r = _topology(shape, ids[keep], volume)
    np.testing.assert_array_equal(mask, keep)
    assert r["isolated_cavities"] == 2
    np.testing.assert_allclose(r["void_volumes_m3"], np.sort(volume[ids[~keep]])[::-1])
    with pytest.raises(ValueError, match="protected"):
        _topology(shape, ids[keep][1:], volume)
    keep = skin(shape).reshape(shape)
    keep[2, 2, 2] = True
    with pytest.raises(ValueError, match="disconnected"):
        _topology(shape, ids[keep], volume)


@pytest.mark.parametrize(
    ("floor", "pressure"),
    [(-0.01, None), (1.01, None), (float("nan"), 100), (True, 2), (0, -1), (None, float("inf"))],
)
def test_invalid_screen_rejected_before_flow(tmp_path, floor, pressure):
    from terra.evolve import _clearance_policy

    cfg = dict(sample(), min_separation=floor, screen_pressure_Pa=pressure)
    with pytest.raises(ValueError, match="clearance|min_separation|screen_pressure_Pa"):
        _clearance_policy(floor, pressure)
    with pytest.raises(ValueError):
        execute(cfg, tmp_path / "study")
    assert not (tmp_path / "study" / "flow-000").exists()


@pytest.mark.astra
def test_clearance_screens_before_reanalysis_and_preserves_evidence(tmp_path):
    pytest.importorskip("astra_les")
    cfg = sample()
    source = tmp_path / "source"
    execute(cfg["wing"], source)
    bad = tmp_path / "bad"
    with pytest.raises(ValueError, match="clearance screen"):
        execute(dict(cfg, screen_pressure_Pa=1e12), bad, source=source)
    assert not (bad / "flow-001").exists()
    fail = json.loads((bad / "screen-001.json").read_text())
    assert fail["limiting_case"] == "uniform"
    assert not fail["accepted"] and fail["uniform"]["minimum"]["ratio"] < 0
    assert json.loads((bad / "status.json").read_text())["status"] == "failed"
    good = tmp_path / "good"
    cfg.update(min_separation=0.1, screen_pressure_Pa=1)
    result = execute(cfg, good, source=source)
    for cycle, row in enumerate(result["history"], 1):
        screen = json.loads((good / f"screen-{cycle:03d}.json").read_text())
        assert screen["accepted"] and screen["required_ratio"] == 0.1
        assert screen["uniform"]["pressure_Pa"] == 1
        assert screen["snapshots"][0]["step"] == 1
        assert row["screen_min_separation_ratio"] == min(
            screen[k]["minimum"]["ratio"] for k in ("uniform", "static")
        )


@pytest.mark.astra
def test_tracked_redesign_preserves_peak_between_snapshots(tmp_path):
    pytest.importorskip("astra_les")
    cfg = sample()
    cfg["wing"].update(track_extrema=True, snapshots=2)
    cfg["cycles"] = 1
    root = tmp_path / "tracked"
    row = execute(cfg, root)["history"][0]
    out = json.loads((root / "flow-001" / "summary.json").read_text())
    assert row["stress_samples"] == cfg["wing"]["steps"]
    for k in ("peak_stress_Pa", "stress_step", "stress_cell_id"):
        assert row[k] == out[k] == out["envelope"][k]
    with np.load(root / "flow-001" / "fields.npz") as saved:
        assert row["snapshot_peak_stress_Pa"] == saved["peak_von_mises"].max()
        assert row["peak_stress_Pa"] >= row["snapshot_peak_stress_Pa"]
        assert row["stress_cell_id"] in saved["cell_ids"]
        assert row["stress_step"] not in saved["step"]


@pytest.mark.parametrize("bad", [True, 1, "yes"])
def test_require_tracked_peak_before_starting_solver(tmp_path, bad):
    cfg = sample()
    cfg["design"]["include_global_peak"] = bad
    with pytest.raises(ValueError, match="track_extrema|boolean"):
        execute(cfg, tmp_path / "invalid")
    assert not (tmp_path / "invalid" / "flow-000").exists()


@pytest.mark.astra
def test_static_design_can_add_global_event_at_its_own_time(tmp_path):
    pytest.importorskip("astra_les")
    from tools.evolution_audit import audit

    cfg = sample()
    cfg["wing"].update(track_extrema=True, snapshots=2)
    cfg["design"].update(include_global_peak=True, first_step=100)
    root = tmp_path / "peak"
    info = execute(dict(cfg, min_separation=0.1, screen_pressure_Pa=1), root)
    for i, row in enumerate(info["history"], 1):
        source = root / f"flow-{i - 1:03d}"
        record = json.loads((root / f"screen-{i:03d}.json").read_text())
        design = root / f"design-{i:03d}"
        meta = json.loads((design / "metadata.json").read_text())
        event = meta["global_peak"]
        step = event["step"]
        assert event["added"] and row["prior_peak_added"] == 1
        assert event["weight"] == 0.5 and row["sampled_loads"] == 2
        assert 1 < step < 100 and row["prior_peak_step"] == step
        assert meta["steps"] == [step, 100] and meta["snapshot_steps"] == [100]
        assert record["global_peak"]["step"] == step
        assert [x["step"] for x in record["snapshots"]] == [1, step, 100]
        with (
            np.load(source / "envelope.npz") as a,
            np.load(source / "fields.npz") as f,
            np.load(design / "evolution.npz") as e,
        ):
            expected = np.zeros_like(e["final_loads"])
            expected[:, f["node_ids"]] = [a["critical_force"], f["force"][-1]]
            np.testing.assert_array_equal(e["final_loads"], expected)
    assert info["history"][0]["updated_peak_step"] == info["history"][1]["prior_peak_step"]
    audit(root)
    with np.load(source / "envelope.npz") as a:
        changed = dict(a)
    changed["critical_force"] *= -1
    np.savez_compressed(source / "envelope.npz", **changed)
    with pytest.raises(ValueError, match="checksum"):
        execute(cfg["design"], tmp_path / "corrupt", source=source)
