"""The endpoint history is separate from sparse visualization frames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.cli import execute
from terra.flapping import cycles
from terra.square_flag import SquareFlag, estimate_square_flag
from tools.square_audit import inspect
from tools.square_matrix import configurations


def test_measures_full_excursion_and_stability():
    t = np.linspace(0.01, 40, 4000)
    signal = 0.406 * np.sin(2 * np.pi * 0.263 * t - 0.72)
    metric = cycles(t, signal, after=3.0, drag=np.cos(t), lift=signal, work=t * 0.001)
    assert metric["settled"] and metric["passed"]
    assert len(metric["cycles"]) == 6
    assert_allclose(metric["St"], 0.263, rtol=2e-6)
    assert_allclose(metric["excursion"]["mean"], 0.812, rtol=2e-5)
    assert not cycles(t, signal * 2)["passed"]
    assert not cycles(t, signal * (1 + t / 10))["settled"]
    assert not cycles(t, signal, after=21.0)["settled"]
    assert not cycles(t, signal * 1.0e-13)["settled"]
    assert not cycles(t, 0 * t)["settled"]
    with pytest.raises(ValueError, match="increasing"):
        cycles(t[::-1], signal)


def test_grid_material_and_boundary():
    config = json.loads((Path(__file__).parents[1] / "cases" / "square-flag.json").read_text())
    out = estimate_square_flag(config)
    assert out["duration_s"] == 40
    assert out["shape"] == (161, 128, 64)
    x = SquareFlag()
    p = x.plate()
    assert_allclose([p.mass.sum(), p.B], [1.0, 1e-4], rtol=1e-12)
    # Large free rotation reverses the sheet normal. It is not an inversion.
    u = p.points * np.array([-2.0, 0.0, 0.0])
    assert p.potential(p.geometry(u)) < 1e-22
    wall = p.surface.wall(u, np.zeros_like(u))
    assert_allclose(wall.normal[:, 2], -1.0)
    u[155] = [5.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="fold"):
        p.geometry(u)
    for opts in (
        dict(plate_cells=7),
        dict(plate_cells=4),
        dict(cells_per_length=3),
        dict(lattice_speed=0.08, plate_cells=48),
        dict(snapshots=22222),
        dict(box=[1, 1, 1, 1]),
        dict(marker_kernel="missing"),
    ):
        with pytest.raises(ValueError):
            SquareFlag(**opts)


def test_marker_subdivision_detects_alternating_columns():
    # A single cell-centre marker cannot see this grid-scale velocity.
    for subdivision in [1, 2]:
        p = SquareFlag(marker_subdivision=subdivision).plate()
        v = np.zeros_like(p.points)
        v[:, 2] = p.points[:, 0] * (-1.0) ** np.rint(p.points[:, 1] / p.pitch)
        marker_velocity = p.surface.H @ v
        if subdivision == 1:
            assert_allclose(marker_velocity, 0, atol=1e-14)
        else:
            assert np.max(np.abs(marker_velocity)) > 0.4
            assert np.linalg.matrix_rank(p.surface.H[:, ~p.fixed].toarray()) == sum(~p.fixed)


@pytest.mark.astra
@pytest.mark.parametrize("kernel", ["roma", "linear"])
def test_sheet_couples_and_flips_seed(tmp_path, kernel):
    trajectories = []
    for i, sign in enumerate([1, -1]):
        cfg = dict(
            kind="square-flag",
            cells_per_length=8,
            plate_cells=8,
            marker_kernel=kernel,
            steps=20,
            ramp_steps=200,
            seed_m_s=sign * 0.001,
            box=[2, 4, 3, 3],
            threads=1,
            snapshots=4,
        )
        path = tmp_path / str(i)
        report = execute(cfg, path)
        assert not report["measurement"]["passed"]
        assert report["measurement"]["fold_screen_passed"]
        assert report["max_ratio"] <= 1 and report["relative_energy_error"] < 1e-7
        assert estimate_square_flag(cfg, path)["projected_wall_s"] > 0
        history = np.genfromtxt(path / "history.csv", delimiter=",", names=True)
        assert np.array_equal(history["step"], np.arange(1, 21))
        assert_allclose(
            report["turn_energy_fraction"],
            history["turn_correction_J"].sum() / history["bending_J"].sum(),
        )
        audited, csv = inspect(path, cfg)
        assert audited["measurement"] == report["measurement"]
        assert audited["checks"]["frames"] == 4
        assert_allclose(csv["tip_z_m"], history["tip_z_m"])
        trajectories.append(history)
        with np.load(path / "fields.npz") as d:
            assert d["faces"].shape == (64, 4)
            assert_allclose(d["u"][:, :9], 0.0)
            assert_allclose(
                d["force"].sum(axis=1)[:, 2] * 2, history["CL"][d["step"] - 1], atol=1e-13
            )
            assert_allclose(
                d["membrane_J"].sum(axis=1) + d["bending_J"].sum(axis=1),
                history["elastic_J"][d["step"] - 1],
                atol=1e-13,
            )
    with np.load(path / "fields.npz") as f:
        fields = dict(f)
    fields["stress_Pa"][0, 0, 0, 0] += 0.01
    np.savez(path / "fields.npz", **fields)
    with pytest.raises(ValueError, match="stress_Pa"):
        inspect(path)
    a, b = trajectories
    assert_allclose(a["tip_z_m"], -b["tip_z_m"], atol=1e-12)
    assert_allclose(a["CD"], b["CD"], atol=1e-10)


def test_flag_controls_change_only_the_declared_input():
    configs = dict(configurations(24, 1))
    base = configs["square-local-long-24"]
    assert base["steps"] == 60000 and base["plate_cells"] == 30
    for name, change in [
        ("mirrored", dict(seed_m_s=-0.001)),
        ("perturbed", dict(seed_m_s=0.05)),
        ("fine", dict(plate_cells=60)),
        ("linear", dict(marker_kernel="linear")),
    ]:
        assert configs[f"square-local-long-{name}-24"] == dict(base, **change)


def test_reflect_before_measuring_last_six_cycles():
    from tools.square_audit import reflection

    t = np.arange(1, 8001) * 0.01
    z = (0.3 + 0.0001 * t) * np.sin(2 * np.pi * 0.233 * t)
    original = {"time_s": t, "tip_z_m": z, "CL": np.gradient(z), "CD": z * z}
    reverse = dict(original, tip_z_m=-z, CL=-original["CL"])
    d = reflection(original, reverse, 2.0)
    assert d["relative_excursion_change"] == 0
    assert d["relative_frequency_change"] == 0
    assert all(entry["peak"] == 0 for entry in d["difference"].values())
    assert cycles(t, -z, after=2)["excursion"]["mean"] != cycles(t, z, after=2)["excursion"]["mean"]
    bad = dict(reverse, tip_z_m=-z * 1.02)
    assert reflection(original, bad, 2.0)["relative_excursion_change"] == pytest.approx(0.02)
    with pytest.raises(ValueError, match="clock"):
        reflection(original, dict(reverse, time_s=t + 0.01), 2.0)
