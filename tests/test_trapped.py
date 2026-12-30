"""Checks for discrete, conforming acoustic cavities in a retained design."""

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra import pockets
from terra.cli import execute, main
from terra.mesh import compact_mesh
from terra.study import estimate
from terra.trapped import fill_case, logical_cells
from terra.wing import WingCase, _signature, build_wing
from tools.pocket_check import inputs


def chamber(ijk, name="tail", shape=(6, 6, 4)):
    i = np.asarray(ijk)
    return dict(
        name=name,
        cells=[i.min(axis=0).tolist(), (i.max(axis=0) + 1).tolist()],
        cell_ids=np.sort(np.ravel_multi_index(i.T, shape)).tolist(),
        rho_kg_m3=1.25,
        sound_m_s=320.0,
        initial_Pa=25.0,
    )


def fixture(path):
    cfg = inputs()
    cfg["pockets"] = [dict(cfg["pockets"][1], filled=False, initial_Pa=0)]
    c = WingCase(**cfg)
    full = c.structural_geometry
    extra = chamber([[1, 1, 1], [2, 1, 1], [1, 2, 1]])
    rest = chamber([[1, 4, 2]], name="root")
    void, _ = pockets.masks(c)
    void[extra["cell_ids"] + rest["cell_ids"]] = True
    cut = compact_mesh(full, np.unique(full.cells[~void]), np.flatnonzero(~void))
    np.savez(
        path / "binary.npz",
        points=cut.points,
        cells=cut.cells,
        cell_ids=cut.cell_ids,
        node_ids=cut.node_ids,
    )
    return dict(cfg, kind="wing"), cut


def test_reproduce_cut_and_virtual_work(tmp_path):
    cfg, cut = fixture(tmp_path)
    raw = fill_case(cfg, tmp_path, pressure=60)
    assert len(cfg["pockets"]) == 1
    assert [p["name"] for p in raw["pockets"]] == ["aft", "gas29", "gas42"]
    assert not raw["pockets"][0]["filled"]
    with pytest.raises(ValueError, match="no unassigned"):
        fill_case(raw, tmp_path)
    sizing = estimate(raw)
    assert sizing["structural_cells"] == len(cut.cells)
    assert sizing["pocket_cells"] == 4
    assert sizing["pocket_nodes"] == 24
    raw.pop("kind")
    c = WingCase(**raw)
    mesh, _, solid = build_wing(c)
    assert_array_equal(mesh.cell_ids, cut.cell_ids)
    assert_array_equal(mesh.cells, build_wing(c, tmp_path)[0].cells)
    fluids = pockets.regions(c, mesh)
    assert len(fluids) == 2
    full = c.structural_geometry
    for r, p in zip(fluids, c.pockets[1:]):
        ids = p.element_ids(c.shape)
        assert_array_equal(logical_cells(p, c.shape), full.cells[ids])
        assert_array_equal(r.flow.points[r.flow.wet_faces], mesh.points[r.surface.faces])
        force = pockets.force(r)
        assert_allclose(force.sum(axis=0), 0, atol=2e-15)
        assert_allclose(np.cross(mesh.points, force).sum(axis=0), 0, atol=2e-15)
        assert_allclose(np.sum(mesh.points * force), 3 * 60 * r.flow.volume)
        ds = 1.0e-5 * r.surface.reference
        r.flow.trial_displacement(ds, np.zeros_like(ds), np.ones(len(ds)))
        r.flow.commit()
        assert_allclose(r.flow.mean_pressure, 60 - 3e-5 * r.flow.bulk, rtol=1e-12)
        assert abs(r.flow.balance["defect_J"]) < 1e-19
    wet = np.concatenate([r.surface.faces.ravel() for r in fluids])
    assert_array_equal(np.unique(pockets.wall_nodes(c, mesh)), np.unique(wet))
    assert "cell_ids" not in _signature(c, solid)["pockets"][0]
    assert _signature(c, solid)["pockets"][1]["cell_ids"] == [29, 33, 53]


def test_cli_fill_exclusive(tmp_path):
    cfg, _ = fixture(tmp_path)
    src = tmp_path / "wing.json"
    src.write_text(json.dumps(cfg))
    dst = tmp_path / "gas.json"
    cmd = ["fill", str(src), "--design", str(tmp_path), "--out", str(dst), "--sound", "333"]
    assert main(cmd) == 0
    data = dst.read_text()
    assert json.loads(data)["pockets"][2]["sound_m_s"] == 333
    assert main(cmd + ["--pressure", "50"]) == 1
    assert dst.read_text() == data


@pytest.mark.parametrize(
    "change",
    [
        dict(cell_ids=[]),
        dict(cell_ids=[29, 29]),
        dict(cell_ids=[53, 29]),
        dict(cell_ids=[29, 1000]),
        dict(cell_ids=[True]),
        dict(cell_ids=[29, 33.0]),
        dict(cell_ids=[29]),
        dict(lattice={}),
        chamber([[1, 1, 1], [2, 2, 1]]),
        chamber([[1, 1, 1], [2, 1, 1], [2, 1, 2], [2, 2, 2], [2, 3, 2], [1, 3, 2], [1, 2, 2]]),
    ],
)
def test_invalid_cell_selection(change):
    p = chamber([[1, 1, 1], [2, 1, 1]])
    with pytest.raises(ValueError, match="pocket|manifold"):
        WingCase(**dict(inputs(), pockets=[dict(p, **change)]))


def test_concave_pocket_bounds_can_overlap_another_box():
    a = chamber([[1, 1, 1], [1, 2, 1], [1, 3, 1], [2, 1, 1], [3, 1, 1]])
    b = chamber([[3, 3, 1]], "base")
    c = WingCase(**dict(inputs(), pockets=[a, b]))
    void, walls = pockets.masks(c)
    assert void.sum() == 6 and not (void & walls).any()
    del b["cell_ids"]
    assert_array_equal(pockets.masks(replace(c, pockets=[b, a]))[0], void)
    bad = chamber([[2, 3, 1]], "corner")
    with pytest.raises(ValueError, match="wall"):
        replace(c, pockets=[a, bad])
    del bad["cell_ids"]
    with pytest.raises(ValueError, match="wall"):
        replace(c, pockets=[a, bad])


@pytest.mark.astra
def test_irregular_restart_history_and_viewer(tmp_path):
    pytest.importorskip("astra_les")
    from terra.viewer import write_viewer

    cfg, _ = fixture(tmp_path)
    cfg = dict(fill_case(cfg, tmp_path, pressure=40), steps=6, snapshots=6, checkpoint_every=3)
    whole, first, rest = [tmp_path / name for name in ("full", "first", "rest")]
    summary = execute(cfg, whole, design=tmp_path)
    execute(dict(cfg, steps=3, snapshots=3), first, design=tmp_path)
    execute(dict(cfg, snapshots=3), rest, restart=first / "restart", design=tmp_path)
    assert summary["max_ratio"] <= 1.0
    assert summary["max_work_decomposition_error_J"] < 1e-17
    assert summary["max_joint_defect_J"] < 1e-10
    for name, keys in [
        ("fields", ("u", "v", "a", "force", "force_outer")),
        ("pocket-gas29", ("potential_m2_s", "velocity_m_s", "pressure_Pa", "force")),
        ("pocket-gas42", ("potential_m2_s", "velocity_m_s", "pressure_Pa", "force")),
    ]:
        with np.load(whole / f"{name}.npz") as a, np.load(rest / f"{name}.npz") as b:
            for key in keys:
                assert_array_equal(a[key][-3:], b[key])
    write_viewer([whole], tmp_path / "viewer.html", section_forces=True)
    cfg["pockets"][-1]["sound_m_s"] += 1
    with pytest.raises(ValueError, match="restart|mismatch"):
        execute(cfg, tmp_path / "bad", restart=first / "restart", design=tmp_path)
