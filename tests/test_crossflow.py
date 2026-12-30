from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute, read_case
from terra.crossflow import Crossflow, column_inertia, prepare
from terra.viewer import model


def small():
    cfg = read_case(Path(__file__).resolve().parents[1] / "cases" / "crossflow.json")
    cfg.update(
        # Let inlet disturbances propagate the 24 sites to the pipe.
        cells_per_diameter=8,
        shape=[1, 16, 4],
        steps=100,
        ramp_steps=50,
        threads=1,
        snapshots=3,
    )
    cfg["bore"]["inlet"].update(start_s=0.0, duration_s=0.00012)
    return cfg


def test_section_inertia_reproduces_linear_translation_only():
    cfg = small()
    cfg.pop("kind")
    c = Crossflow(**cfg)
    mesh, solid, inside, outer, line = prepare(c)
    assert inside.cells == 4 and outer.count >= 16 * 4
    M = column_inertia(mesh, c.length_m, line)
    for direction in [0, 1, 2]:
        v = np.zeros_like(mesh.points)
        v[:, direction] = mesh.points[:, 2] / c.length_m
        target = line * c.length_m / 3 if direction < 2 else 0.0
        assert v.ravel() @ (M @ v.ravel()) == pytest.approx(target, abs=1.0e-14)
    breathing = mesh.points.copy()
    breathing[:, 2] = 0.0
    assert np.linalg.norm(M @ breathing.ravel()) < 1.0e-18
    assert np.array_equal(solid.fixed[mesh.nodes("inlet", "outlet")], np.ones((64, 3), dtype=bool))
    with pytest.raises(ValueError, match="integer"):
        Crossflow(**dict(cfg, length_m=0.0801))


@pytest.mark.astra
def test_actual_crossflow_with_liquid_pressure_pulse(tmp_path):
    pytest.importorskip("astra_les")
    score = execute(small(), tmp_path / "hybrid")
    assert score["peak_crossflow_m"] > 1.0e-12
    assert score["peak_radial_m"] > 1.0e-9
    assert score["peak_bore_pressure_Pa"] > 1000
    assert score["max_ratio"] <= 1.0
    assert score["max_iterations"] > 1
    assert score["max_energy_defect_J"] < 1.0e-9
    m = model(tmp_path / "hybrid")
    assert m["flow"]["axis"] == 1
    assert m["flow"]["fields"][0]["values"]["shape"] == [3, 81, 56]
