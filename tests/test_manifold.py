"""A face-connected shape can still touch itself at an edge or vertex."""

from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse.csgraph import connected_components

from terra.design import DesignControls
from terra.manifold import inspect, project
from terra.mesh import block, boundary_faces
from terra.solid import Material, Solid
from terra.topology import Topology, face_graph


def support(cap=6, *, locked=False, void=None):
    mesh = block((2.0, 2.0, 2.0), (2, 2, 2))
    material = Material.isotropic(3e6, 0.29, 1400.0)
    solid = Solid(mesh.points, mesh.cells, material, mesh.nodes("x-"))
    mask = np.ones(8, dtype=bool)
    mask[[5, 6]] = False
    mandatory = mask.copy() if locked else np.arange(8) < 4
    opt = Topology(solid, cap / 8, 1.1, solid=mandatory, void=void)
    return opt, mask


def test_vertex_only_and_edge_only_contacts():
    mesh = block((2.0, 2.0, 2.0), (2, 2, 2))
    cells = mesh.cells
    center = mesh.indices[1, 1, 1]
    a = inspect(cells[[0, 7]])
    assert not a["manifold"] and a["split_vertices"] == [center] and a["bad_edges"] == []
    b = inspect(cells[[4, 7]])
    assert b["bad_edges"] == [[center, mesh.indices[2, 1, 1]]] and not b["split_vertices"]
    assert inspect(cells[[4, 5]])["manifold"]
    # A concavity and a sealed cavity both have valid local links.
    assert inspect(cells[1:])["manifold"]
    full = block((3.0, 3.0, 3.0), (3, 3, 3))
    assert inspect(np.delete(full.cells, 13, axis=0))["manifold"]
    # Renumber and reverse cell order. The bad star persists.
    bad = inspect((1000 - cells[[7, 0]]).astype(np.uint32))
    assert bad["split_vertices"] == [1000 - center]
    for bad in (np.array([]), np.array([[1.5] * 8]), -cells):
        with pytest.raises(ValueError):
            inspect(bad)


@pytest.mark.parametrize("limit,added,removed", [(6, 0, 1), (7, 1, 0)])
def test_single_edit_optimum_and_all_load_paths(limit, added, removed):
    opt, mask = support(limit)
    old = opt.cut(mask)
    assert not len(old.dropped)
    assert connected_components(face_graph(old.solid.cells), directed=False)[0] == 1
    old_density = opt.density.copy()
    cut, r = project(opt, old, max_rounds=1)
    assert not r["before"]["manifold"] and r["after"]["manifold"]
    assert len(r["added_cell_ids"]) == added and len(r["removed_cell_ids"]) == removed
    assert r["iterations"] == r["constraints"] == 1
    assert_array_equal(opt.density, old_density)
    assert_array_equal(cut.cells[:4], np.arange(4))
    assert cut.solid.volumes.sum() <= limit + 1e-10
    assert project(opt, cut)[0] is cut
    assert inspect(cut.solid.cells)["manifold"]
    # Check the read-only and reject modes independently of the optimizer.
    assert project(opt, old, boundary="audit")[0] is old
    with pytest.raises(ValueError, match="non-manifold"):
        project(opt, old, boundary="require")
    with pytest.raises(ValueError, match="boundary"):
        DesignControls(0.8, 0.1, 5, boundary="maybe")
    with pytest.raises(ValueError, match="iteration limit"):
        project(opt, old, max_rounds=0)


def test_locked_edges_voids_and_impossible_combination():
    opt, mask = support(7, locked=True, void=np.arange(8) == 5)
    cut, record = project(opt, opt.cut(mask))
    assert record["added_cell_ids"] == [6]
    assert 5 not in cut.cells and np.isin(np.flatnonzero(mask), cut.cells).all()
    opt, mask = support(6, locked=True)
    with pytest.raises(ValueError, match="no manifold cut"):
        project(opt, opt.cut(mask))
    opt, mask = support(6)
    with pytest.raises(ValueError, match="no manifold cut"):
        project(opt, opt.cut(mask), bridges=[4, 7])


def test_closed_threshold_cut_must_also_respect_the_volume_limit():
    opt, _ = support(cap=6)
    old = opt.binary(threshold=0.4)
    assert len(old.cells) == 8 and inspect(old.solid.cells)["manifold"]
    assert project(opt, old, boundary="audit")[0] is old
    with pytest.raises(ValueError, match="volume budget"):
        project(opt, old, boundary="require")
    cut, record = project(opt, old)
    assert record["before"]["manifold"] and record["after"]["manifold"]
    assert record["iterations"] > 0 and len(record["removed_cell_ids"]) == 2
    assert cut.solid.volumes.sum() == pytest.approx(6.0)
    assert_array_equal(cut.cells[:4], np.arange(4))
    assert project(opt, cut, boundary="require")[0] is cut
    assert project(opt, cut)[0] is cut
    with pytest.raises(ValueError, match="protected"):
        project(opt, cut, bridges=record["removed_cell_ids"])
    with pytest.raises(ValueError, match="bridges"):
        project(opt, cut, bridges=[-1])


def test_repair_caps_physical_volume_on_unequal_hexes():
    mesh = block((4.0, 1.0, 1.0), (4, 1, 1))
    points = mesh.points.copy()
    points[points[:, 0] >= 3.0, 0] += 2.0
    law = Material.isotropic(3e6, 0.29, 1400.0)
    base = Solid(points, mesh.cells, law, mesh.nodes("x-"))
    opt = Topology(base, 0.75, 1.1, solid=np.arange(4) == 0)
    # Three of four cells would fit by count, but the third one spans
    # 3 m and would put the supported length above 4.5 m.
    cut, _ = project(opt, opt.binary(0.4))
    assert_array_equal(cut.cells, [0, 1])
    assert cut.solid.volumes.sum() == pytest.approx(2.0)


def test_all_two_by_two_by_two_patterns_against_face_links():
    # Independent graph of quads at each corner, with one arc per shared edge.
    grid = block((1.0, 1.0, 1.0), (2, 2, 2))
    hits = 0
    for keep in product((False, True), repeat=8):
        if not any(keep):
            continue
        cells = grid.cells[np.array(keep)]
        faces = boundary_faces(cells)
        valid = True
        for p in np.unique(faces):
            incident = faces[np.any(faces == p, axis=1)]
            adj = np.array([[len(set(a) & set(b)) == 2 for a in incident] for b in incident])
            if not (adj.sum(1) == 2).all() or connected_components(adj, directed=False)[0] != 1:
                valid = False
                break
        assert inspect(cells)["manifold"] == valid
        hits += int(valid)
    assert hits > 100
