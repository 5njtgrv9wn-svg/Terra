"""End-to-end design evolution and reanalysis on actual compact solids."""

from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute, read_case
from terra.mesh import skin
from terra.output import Run
from terra.solid_archive import archive_solid
from terra.viewer import model
from terra.wing import WingCase, build_wing

CASES = Path(__file__).resolve().parents[1] / "cases"


def test_reload_and_redistribute(tmp_path):
    c = read_case(CASES / "bracket.json")
    c.update(
        size_m=[0.08, 0.03, 0.04],
        shape=[8, 3, 4],
        design=dict(volume_fraction=0.76, filter_radius_m=0.016, iterations=4),
    )
    folder = tmp_path / "before"
    a = execute(c, folder)
    assert a["binary_surface"]["after"]["manifold"]
    with np.load(folder / "binary.npz") as archive:
        solid = archive_solid(archive)
        magnitude = np.stack([np.linalg.norm(solid.static(f), axis=1) for f in archive["loads"]])
        i = a["binary_max_displacement_case_zero_based"]
        n = archive["node_ids"].tolist().index(a["binary_max_displacement_node_id"])
        assert magnitude[i, n] == pytest.approx(magnitude.max())
        assert a["binary_max_displacement_m"] == pytest.approx(magnitude.max())
        chosen = a["binary_field_case_zero_based"]
        assert a["binary_field_max_displacement_m"] == pytest.approx(magnitude[chosen].max())
    assert a["binary_volume_fraction"] <= 0.76 + 1.0e-10
    assert a["added_m3"] > 0 and a["removed_m3"] > 0
    assert a["final_compliance_J"] < a["initial_compliance_J"]
    state = model(folder)
    assert state["fields"][0]["values"]["shape"] == [5, 96]
    other = tmp_path / "after"
    b = execute(dict(c, forces_N=[[0.0, 100.0, 0.0]]), other, seed=folder)
    assert b["binary_volume_fraction"] <= 0.76 + 1.0e-10
    with np.load(other / "binary.npz") as kept:
        assert np.isin(b["binary_bridge_ids"], kept["cell_ids"]).all()
    with np.load(folder / "evolution.npz") as base, np.load(other / "evolution.npz") as latest:
        np.testing.assert_array_equal(base["density"][-1], latest["density"][0])
        assert np.max(abs(latest["density"][-1] - latest["density"][0])) > 1.0e-3
        np.testing.assert_array_equal(latest["density"][:, base["protected"]], 1.0)
    assert b["binary_mass_kg"] < b["full_mass_kg"]
    with pytest.raises(ValueError, match="envelope"):
        execute(dict(c, size_m=[0.081, 0.03, 0.04]), tmp_path / "bad", seed=folder)


def test_les_snapshot_load_transfer_and_preserved_skin(tmp_path):
    # A synthetic static pressure history checks file transfer independently
    # of the ASTRA backend. It is not used as a fluid validation result.
    cfg = read_case(CASES / "wing-small.json")
    cfg.update(shape=[6, 10, 4], steps=20)
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    mesh, surface, _ = build_wing(c)
    source = tmp_path / "loads"
    pressure = surface.normal[:, 2] * -20.0
    total = surface.pressure(pressure)
    with Run(source, cfg) as run:
        np.savez(
            run.path / "fields.npz",
            points=mesh.points,
            cells=mesh.cells,
            node_ids=np.arange(len(mesh.points)),
            cell_ids=np.arange(len(mesh.cells)),
            step=[1, 11, 20],
            force=[total * 0.1, total, total * 0.8],
        )
    design = tmp_path / "cut"
    summary = execute(
        dict(
            kind="wing-design",
            design=dict(volume_fraction=0.8, filter_radius_m=0.009, iterations=3),
        ),
        design,
        source=source,
    )
    cut, surf, _ = build_wing(c, design)
    np.testing.assert_array_equal(surface.reference, surf.reference)
    np.testing.assert_array_equal(surface.area, surf.area)
    assert np.isin(np.flatnonzero(skin(c.shape)), cut.cell_ids).all()
    assert summary["binary_cells"] < len(mesh.cells)
    with np.load(design / "binary.npz") as z:
        assert z["loads"].shape == (2, len(cut.points), 3)
        np.testing.assert_allclose(z["loads"][0].sum(axis=0), total.sum(axis=0), atol=1.0e-12)
    with pytest.raises(ValueError, match="geometry"):
        build_wing(WingCase(**dict(vars(c), span_m=0.17)), design)


def test_replay_of_compact_sleeve(tmp_path):
    cfg = read_case(CASES / "sleeve-design.json")
    cfg["tube_case"].update(shape=[3, 8, 4], steps=15)
    cfg["design"].update(iterations=2, volume_fraction=0.94)
    result = execute(cfg, tmp_path / "sleeve")
    assert result["binary_volume_fraction"] <= 0.94 + 1.0e-10
    assert result["binary_fsi"]["worst_accepted_ratio"] <= 1.0
    assert result["binary_fsi"]["max_displacement_m"] > 0.0


def test_equilibrium_archive_rejects_ambiguous_loads_and_clock(tmp_path):
    from terra.design import saved_wing_loads
    from terra.output import save_json

    cfg = read_case(CASES / "wing-small.json")
    cfg.update(shape=[6, 10, 4], steps=20, snapshots=3)
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    m = c.structural_geometry
    save_json(tmp_path / "status.json", dict(status="complete", samples=20))
    save_json(tmp_path / "metadata.json", dict(restart_step=0))
    force = np.arange(9 * len(m.points), dtype=float).reshape(3, -1, 3)
    base = dict(
        cell_ids=np.arange(len(m.cells)),
        node_ids=np.arange(len(m.points)),
        points=m.points,
        cells=m.cells,
        step=np.array([1, 10, 20]),
        force=force,
    )

    def load(first=10, **changes):
        np.savez(tmp_path / "fields.npz", **dict(base, **changes))
        return saved_wing_loads(c, m, tmp_path, first)

    lifted, active, ids, steps = load()
    np.testing.assert_array_equal(lifted, force[1:])
    np.testing.assert_array_equal(ids, base["node_ids"])
    np.testing.assert_array_equal(steps, [10, 20])
    assert active.all()
    for bad in (force[:, :1], force[1:], force[..., :1], force.astype(complex)):
        with pytest.raises(ValueError, match="force"):
            load(force=bad)
    bad = force.copy()
    bad[0, -1, 2] = np.nan  # Check the whole archive, even outside the selection.
    with pytest.raises(ValueError, match="force"):
        load(force=bad)
    for key in ("node_ids", "cell_ids"):
        values = base[key].copy()
        values[1] = values[0]
        with pytest.raises(ValueError, match="references"):
            load(**{key: values})
    with pytest.raises(ValueError, match="envelope"):
        load(cells=m.cells.astype(float))
    with pytest.raises(ValueError, match="envelope"):
        load(cells=m.cells[:, ::-1])
    with pytest.raises(ValueError, match="envelope"):
        load(points=m.points + 0.01)
    for bad in (
        [1, 10, 10],
        np.array([1, 18, 17], dtype=np.uint32),
        [0, 10, 20],
        [1, 10, 21],
        [1.0, 10.0, 20.0],
        [[1, 10, 20]],
        [1, 11, 20],
        [1, 10],
    ):
        with pytest.raises(ValueError, match="snapshot|clock"):
            load(step=bad)
    with pytest.raises(ValueError, match="after"):
        load(21)

    # A syntactically consistent compact mapping cannot remove a root skin cell.
    from terra.mesh import compact_mesh

    cells = np.delete(np.arange(len(m.cells)), np.ravel_multi_index((1, 0, 1), m.shape))
    nodes = np.unique(m.cells[cells])
    sub = compact_mesh(m, nodes, cells)
    with pytest.raises(ValueError, match="skin"):
        load(
            points=sub.points,
            cells=sub.cells,
            cell_ids=cells,
            node_ids=nodes,
            force=force[:, nodes],
        )
    save_json(tmp_path / "status.json", dict(status="complete", samples=12))
    with pytest.raises(ValueError, match="clock"):
        load(step=[9, 14, 20])
    save_json(tmp_path / "metadata.json", dict(restart_step=8))
    np.testing.assert_array_equal(load(step=[9, 14, 20])[3], [14, 20])
    save_json(tmp_path / "status.json", dict(status="complete", samples=0))
    with pytest.raises(ValueError, match="zero accepted"):
        load(u=np.zeros_like(force))
    save_json(tmp_path / "status.json", dict(status="failed", samples=12))
    with pytest.raises(ValueError, match="completed"):
        load(step=[9, 14, 20])
