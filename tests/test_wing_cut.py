"""Raw wing geometry must be as well attached as an optimized cut."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from terra.layup import clamped_wing
from terra.mesh import compact_mesh, skin
from terra.output import save_json
from terra.wing import WingCase, build_wing
from terra.wing_cut import validate_cut


@pytest.fixture
def case():
    cfg = json.loads((Path(__file__).parents[1] / "cases/wing-sharp.json").read_text())
    cfg.pop("kind")
    return WingCase(**dict(cfg, shape=[7, 7, 7], modes=2))


def archive(folder, c, kept, **overrides):
    mesh = c.structural_geometry
    ids = np.flatnonzero(kept)
    cut = compact_mesh(mesh, np.unique(mesh.cells[ids]), ids)
    fields = dict(points=cut.points, cells=cut.cells, node_ids=cut.node_ids, cell_ids=ids)
    np.savez(folder / "binary.npz", **dict(fields, **overrides))
    return fields


def config(folder, boundary="require", **kwargs):
    save_json(folder / "status.json", dict(status="complete"))
    save_json(
        folder / "case.json", dict(kind="wing-design", design=dict(boundary=boundary), **kwargs)
    )


def test_corner_attached_island_rejected_even_for_audit(case, tmp_path):
    # Four noncoplanar corner attachments fool a rigid-motion or rank check.
    kept = skin(case.shape).reshape(case.shape)
    for i, j, k in ((2, 2, 2), (2, 4, 4), (4, 2, 4), (4, 4, 2)):
        kept[i, j, k] = kept[1 if i == 2 else 5, j, k] = True
    archive(tmp_path, case, kept)
    mesh, _, _ = build_wing(case, tmp_path)
    np.testing.assert_array_equal(mesh.cell_ids, np.flatnonzero(kept))
    kept[3, 3, 3] = True
    archive(tmp_path, case, kept)
    with pytest.raises(ValueError, match="face-connected"):
        build_wing(case, tmp_path)
    config(tmp_path, "audit")
    with pytest.raises(ValueError, match="face-connected"):
        build_wing(case, tmp_path)


@pytest.mark.parametrize(
    "offset, detail", [((3, 3, 2), "bad edges = 1"), ((3, 3, 3), "split vertices = 1")]
)
def test_connected_singular_cut_requires_explicit_audit(case, tmp_path, offset, detail):
    # Two enclosed holes meet along one edge, or at one corner only.
    kept = np.ones(case.shape, bool)
    kept[2, 2, 2] = kept[offset] = False
    archive(tmp_path, case, kept)
    with pytest.raises(ValueError, match="non-manifold"):
        build_wing(case, tmp_path)
    for policy in ("repair", "require"):
        config(tmp_path, policy)
        with pytest.raises(ValueError, match=detail):
            build_wing(case, tmp_path)
    config(tmp_path, "audit")
    with pytest.warns(RuntimeWarning, match=detail):
        mesh, _, _ = build_wing(case, tmp_path)
    np.testing.assert_array_equal(mesh.cell_ids, np.flatnonzero(kept))
    config(tmp_path, "other")
    with pytest.raises(ValueError, match="boundary"):
        build_wing(case, tmp_path)


@pytest.mark.parametrize(
    "removed, options", [((3, 0, 3), {}), ((2, 3, 4), {"spars": [2]}), ((4, 2, 3), {"ribs": [2]})]
)
def test_intact_nodes_do_not_imply_intact_skin_or_web(case, tmp_path, removed, options):
    kept = np.ones(case.shape, bool)
    kept[removed] = False
    data = archive(tmp_path, case, kept)
    assert len(data["node_ids"]) == np.prod(np.asarray(case.shape) + 1)
    config(tmp_path, "audit", **options)
    with pytest.raises(ValueError, match="skin"):
        build_wing(case, tmp_path)


def test_completed_status_and_geometry_types(case, tmp_path):
    kept = np.ones(case.shape, bool)
    data = archive(tmp_path, case, kept)
    config(tmp_path)
    for status in ("failed", "running"):
        save_json(tmp_path / "status.json", dict(status=status))
        with pytest.raises(ValueError, match="completed"):
            build_wing(case, tmp_path)
    config(tmp_path)
    for name, dtype in (("cells", float), ("points", complex)):
        archive(tmp_path, case, kept, **{name: data[name].astype(dtype)})
        with pytest.raises(ValueError, match="geometry"):
            build_wing(case, tmp_path)
    archive(tmp_path, case, kept, node_ids=np.append(data["node_ids"], data["node_ids"][-1]))
    with pytest.raises(ValueError, match="references"):
        build_wing(case, tmp_path)
    save_json(tmp_path / "case.json", dict(kind="solid-design"))
    with pytest.raises(ValueError, match="wing-design"):
        build_wing(case, tmp_path)


def test_history_protections_and_true_volume(case, tmp_path):
    kept = skin(case.shape)
    protected = kept.copy()
    void = ~kept
    data = archive(tmp_path, case, kept, protected=protected[kept])
    full = clamped_wing(case, case.structural_geometry)
    actual = full.volumes[kept].sum() / full.volumes.sum()
    assert abs(actual - kept.mean()) > 0.01
    path = tmp_path / "case.json"
    save_json(path, dict(kind="wing-design", design=dict(volume_fraction=actual)))
    history = tmp_path / "evolution.npz"
    np.savez(history, protected=protected, void=void)
    mesh, _, _ = build_wing(case, tmp_path)
    np.testing.assert_array_equal(mesh.cell_ids, data["cell_ids"])
    for key in ("protected", "void"):
        masks = dict(protected=protected, void=void)
        masks[key] = np.ones_like(kept)
        np.savez(history, **masks)
        with pytest.raises(ValueError, match=key):
            build_wing(case, tmp_path)
    np.savez(history, protected=protected, void=void)
    save_json(path, dict(kind="wing-design", design=dict(volume_fraction=actual - 1e-5)))
    with pytest.raises(ValueError, match="volume budget"):
        build_wing(case, tmp_path)


def test_compact_protection_flags_agree_with_skin_and_history(case, tmp_path):
    kept = np.ones(case.shape, bool)
    mask = skin(case.shape)
    archive(tmp_path, case, kept, protected=np.zeros_like(mask))
    with pytest.raises(ValueError, match="protected"):
        build_wing(case, tmp_path)
    archive(tmp_path, case, kept, protected=mask)
    np.savez(tmp_path / "evolution.npz", protected=np.ones_like(mask))
    with pytest.raises(ValueError, match="history disagree"):
        build_wing(case, tmp_path)


def test_empty_pocket_remains_a_void_with_intact_walls(case, tmp_path):
    air = dict(name="gap", cells=[[3, 3, 3], [4, 4, 4]], filled=False, rho_kg_m3=1, sound_m_s=343)
    c = replace(case, pockets=[air])
    full = c.structural_geometry
    all_cells = np.ones(c.shape, bool)
    data = archive(tmp_path, c, all_cells)
    validate_cut(case, full, data["node_ids"], data["cell_ids"])
    with pytest.raises(ValueError, match="pocket"):
        build_wing(c, tmp_path)
    all_cells[3, 3, 3] = False
    archive(tmp_path, c, all_cells)
    mesh, _, _ = build_wing(c, tmp_path)
    np.testing.assert_array_equal(mesh.cell_ids, np.flatnonzero(all_cells))
    all_cells[3, 3, 2] = False
    archive(tmp_path, c, all_cells)
    with pytest.raises(ValueError, match="pocket"):
        build_wing(c, tmp_path)
