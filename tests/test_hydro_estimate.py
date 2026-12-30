"""Hydrofoil estimates keep rigid time separate from coupled iterations."""

import json
from pathlib import Path

import pytest

from terra.study import estimate


def test_separate_timing_and_snapshot_cost(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / "cases" / "hydrofoil.json").read_text())
    small = dict(cfg, rigid_steps=100, ramp_steps=40, steps=10, snapshots=2)
    stats = {
        "precursor": {"seconds": 12.0, "steps": 100},
        "control": {"seconds": 1.4, "steps": 10},
        "coupled_seconds": 3.0,
    }
    data = dict(
        status=dict(status="complete", samples=10, elapsed_s=17.4),
        summary=stats,
        case=small,
    )
    for key, value in data.items():
        (tmp_path / (key + ".json")).write_text(json.dumps(value))
    out = estimate(cfg, tmp_path)
    assert out["projected_wall_s"] == pytest.approx(
        1 + 0.12 * cfg["rigid_steps"] + 0.44 * cfg["steps"]
    )
    assert out["lattice_updates"] == (cfg["rigid_steps"] + 2 * cfg["steps"]) * out["sites"]
    assert out["peak_checkpoint_disk_bytes"] == 160 * out["sites"]
    twin = dict(cfg, confinement="mirror-z")
    with pytest.raises(ValueError, match="matching"):
        estimate(twin, tmp_path)
    doubled = estimate(twin)
    assert doubled["sites"] == 2 * out["sites"]
    assert doubled["snapshot_uncompressed_bytes"] == out["snapshot_uncompressed_bytes"]
    still = estimate(
        dict(cfg, speed_m_s=0, net_weight=False, rigid_steps=0, ramp_steps=0, paired_rigid=False)
    )
    assert still["peak_checkpoint_disk_bytes"] == 0
    assert still["lattice_updates"] == still["steps"] * still["sites"]
