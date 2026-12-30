"""A grid shift cannot add physical load or artificially loosen convergence."""

from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute, read_case
from tools.phase_wing import fixture, quadrature, run


def example():
    c = read_case(Path(__file__).parents[1] / "cases/wing-springs.json")
    return dict(
        c,
        steps=70,
        shape=[6, 8, 4],
        modes=3,
        threads=1,
        cells_per_chord=10,
        checkpoint_every=0,
        snapshots=4,
    )


def test_matched_quadrature_and_guard():
    np.testing.assert_array_equal(quadrature(1), [0.0])
    np.testing.assert_array_equal(quadrature(4), [-0.375, -0.125, 0.125, 0.375])
    for n in (0, -1, True, 2.5):
        with pytest.raises(ValueError):
            quadrature(n)
    for invalid in (dict(offset_dx=0.01), dict(checkpoint_every=10), dict(mount=None)):
        with pytest.raises(ValueError):
            fixture(dict(example(), **invalid))


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["diffuse", "sharp"])
def test_single_grid_matches_original_and_two_grids_average(tmp_path, wall):
    pytest.importorskip("astra_les")
    cfg = dict(example(), wall=wall, displaced_mass=wall == "diffuse")
    execute(cfg, tmp_path / "original")
    run(cfg, 1, tmp_path / "one")
    summary = run(cfg, 2, tmp_path / "pair")
    assert summary["max_ratio"] <= 1
    assert len(summary["sampled_fluid_peaks"]) == 2
    assert summary["sampled_fluid_peaks"][0]["max_lattice_mach"] > 0

    def data(label):
        return np.genfromtxt(tmp_path / label / "history.csv", names=True, delimiter=",")

    base, one, pair = map(data, ("original", "one", "pair"))
    assert abs(base["CL"]).max() > 0
    for key in base.dtype.names:
        np.testing.assert_array_equal(base[key], one[key])
    for label, key in [
        ("CL", "CL"),
        ("Qh_J", "generalized_plunge_J"),
        ("Qa_Nm", "generalized_pitch_Nm"),
    ]:
        measured = np.mean([pair[f"grid_{j}_{label}"] for j in range(2)], axis=0)
        np.testing.assert_allclose(measured, pair[key], rtol=1.0e-10, atol=3.0e-15)
    assert abs(pair["grid_1_CL"] - pair["grid_0_CL"]).max() > 1.0e-10
    with np.load(tmp_path / "pair" / "samples.npz") as a:
        np.testing.assert_allclose(
            a["force"], a["grid_force"].mean(axis=1), rtol=1.0e-12, atol=1.0e-19
        )
        q = np.einsum("mij,tfij->tfm", a["support_shapes"], a["grid_force"])
        for k, label in enumerate(["Qh_J", "Qa_Nm"]):
            for j in range(2):
                np.testing.assert_allclose(
                    q[:, j, k], pair[f"grid_{j}_{label}"][a["step"] - 1], rtol=1.0e-11, atol=1.0e-18
                )
        from tools.exterior_study import check_average

        raw = {k: pair[k] for k in pair.dtype.names}
        row = check_average(fixture(cfg), raw, 2, a, after=0.0)
        assert row["frames"] == cfg["snapshots"]
        broken = dict(raw, grid_1_CL=raw["grid_1_CL"] * 0.5)
        with pytest.raises(ValueError, match="averaged"):
            check_average(fixture(cfg), broken, 2, a, after=0.0)
