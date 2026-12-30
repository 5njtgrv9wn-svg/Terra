"""Reconstruct the continuously resized wing in the published comparison."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.materials import get_material
from terra.pockets import masks
from terra.reshape import _decide, _options, _wing
from terra.study import section_resolution

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sections(c):
    """Integrate the linear area law from the two end faces of each brick."""
    mesh = c.structural_geometry
    corners = mesh.points[mesh.cells]
    # Cross product of the diagonals on each planar span-normal section.
    a = corners[:, [5, 6]] - corners[:, [0, 3]]
    b = corners[:, [4, 7]] - corners[:, [1, 2]]
    areas = -0.5 * np.cross(a, b)[:, :, 1]
    assert np.all(areas > 0)
    dy = corners[:, 3, 1] - corners[:, 0, 1]
    assert np.all(dy > 0)
    volume = areas * (dy[:, None] / 2)
    material = get_material(c.material)
    void = masks(c)[0]
    active = ~void
    j = np.unravel_index(np.flatnonzero(active), c.shape)[1]
    mass = np.zeros(c.shape[1] + 1)
    for end in (0, 1):
        np.add.at(mass, j + end, material.density * volume[active, end])
    return mass, {p.name: volume[p.element_ids(c.shape)].sum() for p in c.pockets}


def test_designs():
    data = read("docs/studies/shape-flight.json")
    cfg = data["config"]
    assert cfg["wing"] == read("cases/wing-shape-flight.json")
    assert cfg["design"] == read("cases/wing-shape.json")
    c = _wing(cfg["wing"])
    opt = _options(c, cfg["design"], cfg["cycles"])
    assert data["completed_cycles"] == cfg["cycles"] == 3
    assert data["stop_reason"] == "cycles_completed"
    samples = np.linspace(1, c.steps, c.snapshots, dtype=int)
    assert np.array_equal(data["sample_steps"], samples[samples >= opt.first])
    initial = data["records"][0]
    previous = last_mass = None
    total = 0.0
    for i, row in enumerate(data["records"]):
        assert row["accepted"] and row["cycle"] == i and row["backtrack"] == 0
        scale = np.asarray(row["station_scale"])
        wing = _wing(dict(cfg["wing"], section_thickness_scale=scale.tolist()))
        mass, volumes = sections(wing)
        assert mass.sum() == pytest.approx(row["mass_kg"], rel=1e-12)
        assert row["mass_kg"] == pytest.approx(initial["mass_kg"], rel=1e-12)
        for name, v in volumes.items():
            assert row["chambers"][name]["volume_m3"] == pytest.approx(v, rel=1e-11)
            assert row["chambers"][name]["max_ratio"] <= 1
        assert row["max_ratio"] <= 1
        assert row["virtual_work_relative"] < 1e-8
        np.testing.assert_allclose(
            row["section_cells"],
            section_resolution(wing, fluid=True)["station_max_thickness_cells"],
        )
        assert max(abs(x) for x in row["trace"]["tip_z_m"]) == row["peak_tip_m"]
        if previous is not None:
            assert not _decide(opt, initial, previous, row)
            moved = np.maximum(0, mass - last_mass).sum()
            assert moved == pytest.approx(row["moved_kg"], rel=1e-11, abs=1e-17)
            assert np.max(abs(scale - previous["station_scale"])) <= 0.08 + 1e-14
            total += moved
        else:
            assert np.all(scale == 1)
        previous, last_mass = row, mass
    assert total == pytest.approx(data["total_moved_kg"], rel=1e-11)
    assert previous["peak_stress_Pa"] < 0.67 * initial["peak_stress_Pa"]
    assert previous["peak_tip_m"] < 0.72 * initial["peak_tip_m"]
