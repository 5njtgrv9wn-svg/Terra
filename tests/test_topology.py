"""Compliance sensitivities, material rebalance and unsupported-part checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra.mesh import block
from terra.solid import Material, Solid
from terra.topology import Topology, face_graph

MAT = Material.isotropic(1.0e6, 0.28, 1000.0)


def test_multi_load_compliance_gradient_and_frozen_materials():
    mesh = block((4.0, 2.0, 1.0), (4, 2, 1))
    points = mesh.points.copy()
    points[:, 0] = points[:, 0] ** 1.4
    mats = [MAT, Material.isotropic(2.0e6, 0.2, 1500.0)] * 4
    s = Solid(points, mesh.cells, mats, mesh.nodes("x-"))
    loads = np.stack([mesh.surface("x+").pressure(300.0), mesh.surface("z+").pressure(100.0)])
    weights = [0.75, 0.25]
    x = np.linspace(0.4, 0.6, len(mesh.cells))
    opt = Topology(s, 0.85, 1.5, initial_density=x)
    g = opt.gradient(loads, weights)
    report = opt.evaluate(loads, weights)
    assert_allclose(report["compliance"], np.dot(report["load_compliances"], weights))
    assert_allclose(report["mass"], (x * s.volumes) @ np.tile([1000.0, 1500.0], 4))
    for i in range(len(x)):
        d = np.zeros_like(x)
        # A fourth-order centred difference avoids subtracting nearly equal
        # compliances at the roundoff limit of the two sparse solves.
        d[i] = 1.0e-3
        values = []
        for m in (-2, -1, 1, 2):
            opt.seed(x + m * d)
            values.append(opt.evaluate(loads, weights)["compliance"])
        slope = (8 * (values[2] - values[1]) - (values[3] - values[0])) / (12 * d[i])
        assert_allclose(g[i], slope, rtol=1.0e-7)


def test_nonuniform_cells_redistribute_by_volume_and_exact_resume():
    # Under uniaxial tension in a straight bar, equal densities give equal
    # energy per unit volume, independent of element length.
    mesh = block((4.0, 1.0, 1.0), (4, 1, 1))
    points = mesh.points.copy()
    points[:, 0] = points[:, 0] ** 1.5
    s = Solid(points, mesh.cells, Material.isotropic(1.0e6, 0.0, 1000.0), mesh.nodes("x-"))
    f = mesh.surface("x+").pressure(-40.0)
    opt = Topology(s, 0.5, 2.5)
    step = opt.step(f)
    assert_allclose(step["volume_fraction"], 0.5)
    assert_allclose(step["next_volume_fraction"], 0.5)
    assert_allclose(opt.density, 0.5, atol=1.0e-11)
    opt.seed([0.4, 0.4, 0.4, 0.4])
    x = opt.density.copy()
    a = opt.step(f)
    other = Topology(s, 0.5, 2.5, initial_density=x)
    b = other.step(f)
    assert_array_equal(opt.density, other.density)
    assert a == b


def test_growth_from_zero_after_load_moves_between_independent_bars():
    mesh = block((1.0, 1.0, 1.0), (1, 1, 1))
    points = np.vstack((mesh.points, mesh.points + [0.0, 2.0, 0.0]))
    cells = np.vstack((mesh.cells, mesh.cells + 8))
    s = Solid(points, cells, MAT, points[:, 0] == 0.0)
    f = mesh.surface("x+").pressure(100.0)
    load = np.vstack((np.zeros_like(f), f))
    opt = Topology(s, 0.5, 1.0, initial_density=[1.0, 0.0])
    for target in ([0.0, 1.0], [1.0, 0.0]):
        first = opt.evaluate(load)["compliance"]
        for _ in range(5):
            record = opt.step(load)
            assert record["max_change"] <= 0.2 + 1.0e-14
            assert_allclose(record["added_volume"], record["removed_volume"], atol=1.0e-13)
        assert_allclose(opt.density, target, atol=1.0e-13)
        assert opt.evaluate(load)["compliance"] < 2.0e-6 * first
        cut = opt.binary()
        compact_load = cut.restrict(load)
        compact_u = cut.solid.static(compact_load)
        assert_allclose((load * cut.expand(compact_u)).sum(), opt.evaluate(load)["compliance"])
        assert_allclose(cut.solid.mass, 0.5 * s.mass)
        load = np.roll(load, 8, axis=0)


def test_protected_cantilever_compliance_and_move_limit():
    mesh = block((10.0, 2.0, 4.0), (10, 2, 4))
    fix = mesh.nodes("x-")
    s = Solid(mesh.points, mesh.cells, MAT, fix)
    x, _, z = s.points[s.cells].mean(axis=1).T
    skin = (x < 1.0) | (x > 9.0)
    empty = (x > 6.0) & (x < 8.0) & (z > 1.0) & (z < 3.0)
    load = np.zeros_like(s.points)
    load[mesh.nodes("x+"), 2] = -1.0
    opt = Topology(s, 0.5, 1.55, solid=skin, void=empty, move=0.15)
    first = opt.evaluate(load)
    initial = opt.density.copy()
    for i in range(15):
        prev = opt.density.copy()
        report = opt.step(load)
        assert report["iteration"] == i
        assert_allclose(opt.density[skin], 1.0)
        assert_allclose(opt.density[empty], 0.0)
        assert_allclose(report["next_volume_fraction"], 0.5, atol=1.0e-12)
        assert np.max(np.abs(prev - opt.density)) <= 0.15 + 1.0e-14
        assert_allclose(report["added_volume"], report["removed_volume"], atol=1.0e-11)
    assert opt.evaluate(load)["compliance"] < 0.8 * first["compliance"]
    # Near the clamp, bending demands material in the outer fibres. A
    # lower continuous objective alone cannot guarantee a connected cut.
    outer = opt.active & (x < 3.0) & (np.abs(z - 2.0) > 1.0)
    core = opt.active & (x < 3.0) & (np.abs(z - 2.0) < 1.0)
    assert np.all(opt.density[outer] > initial[outer])
    assert np.all(opt.density[core] < initial[core])
    with pytest.raises(ValueError, match="protected"):
        opt.binary(0.5)


def test_exact_eight_layer_pure_bending_redistribution():
    # Unit-width cantilever with no Poisson contraction. An end traction
    # sigma_x = -z creates exact pure bending. For a uniform initial design
    # each layer's benefit is proportional to its integral of z squared.
    mesh = block((12.0, 1.0, 8.0), (6, 1, 8), origin=(0.0, 0.0, -4.0))
    mat = Material.isotropic(MAT.E, 0.0, MAT.density)
    base = Solid(mesh.points, mesh.cells, mat, mesh.nodes("x-"))
    f = np.zeros_like(mesh.points)
    z = np.arange(-4.0, 5.0)
    for i, (lo, hi) in enumerate(zip(z, z[1:])):
        # Consistent nodal forces on each end face for linear traction.
        f[mesh.indices[-1, :, i], 0] -= (2.0 * lo + hi) / 12.0
        f[mesh.indices[-1, :, i + 1], 0] -= (lo + 2.0 * hi) / 12.0
    opt = Topology(base, 0.5, 0.9, move=0.4)
    opt.step(f)
    expected = np.sqrt(np.diff(z**3))
    expected *= 4.0 / expected.sum()
    assert_allclose(opt.density, np.tile(expected, 6), atol=1.0e-10, rtol=1.0e-10)
    assert opt.density[opt.active].max() > 0.7
    assert opt.density[opt.active].min() < 0.15


def test_binary_reanalysis_prunes_debris_and_rejects_lost_load():
    mesh = block((4.0, 1.0, 1.0), (4, 1, 1))
    s = Solid(mesh.points, mesh.cells, MAT, mesh.nodes("x-"))
    opt = Topology(s, 0.75, 1.0, initial_density=[1.0, 1.0, 0.0, 1.0])
    cut = opt.binary()
    assert_array_equal(cut.cells, [0, 1])
    assert_array_equal(cut.dropped, [3])
    assert_allclose(cut.solid.mass, s.mass * 0.5)
    loads = np.zeros((2,) + mesh.points.shape)
    loads[:, mesh.indices[2].ravel(), 2] = 2.0
    assert_array_equal(cut.expand(cut.restrict(loads)), loads)
    with pytest.raises(ValueError, match="loaded node"):
        cut.restrict(mesh.surface("x+").pressure(1.0))
    with pytest.raises(ValueError, match="protected"):
        Topology(
            s, 0.75, 1.0, initial_density=opt.density, solid=np.array([False, False, False, True])
        ).binary()


def test_binary_does_not_count_shared_edge_as_load_path():
    mesh = block((2.0, 2.0, 1.0), (2, 2, 1))
    s = Solid(mesh.points, mesh.cells, MAT, mesh.nodes("x-"))
    opt = Topology(s, 0.5, 1.0, initial_density=[1.0, 0.0, 0.0, 1.0])
    cut = opt.binary()
    assert_array_equal(cut.cells, [0])
    assert_array_equal(cut.dropped, [3])


def test_face_graph_symmetry_and_masked_cut():
    mesh = block((2.0, 2.0, 1.0), (2, 2, 1))
    graph = face_graph(mesh.cells)
    assert graph.format == "csr"
    assert_array_equal(graph.toarray(), [[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]])
    assert face_graph(mesh.cells[:0]).shape == (0, 0)
    s = Solid(mesh.points, mesh.cells, MAT, mesh.nodes("x-"))
    protected = np.array([True, False, False, True])
    void = np.array([False, True, False, False])
    opt = Topology(s, 0.75, 1.0, solid=protected, void=void)
    with pytest.raises(ValueError, match="protected"):
        opt.cut(protected)
    with pytest.raises(ValueError, match="removes protected"):
        opt.cut(np.array([True, False, False, False]))
    with pytest.raises(ValueError, match="void"):
        opt.cut(np.ones(4, dtype=bool))
    with pytest.raises(ValueError, match="Boolean"):
        opt.cut(np.ones(4))
    result = opt.cut(~void)
    assert_array_equal(result.cells, [0, 2, 3])
    assert_array_equal(result.cells, opt.binary(0.5).cells)
    assert_allclose(result.solid.mass, 0.75 * s.mass)


def test_face_graph_rejects_nonmanifold_faces():
    mesh = block((2.0, 1.0, 1.0), (2, 1, 1))
    broken = np.vstack((mesh.cells, mesh.cells[-1]))
    broken[-1, [1, 2, 5, 6]] += 12
    with pytest.raises(ValueError, match="non-manifold"):
        face_graph(broken)


def test_reject_infeasible_masks_and_undefined_update_without_changing_design():
    mesh = block((4.0, 1.0, 1.0), (4, 1, 1))
    s = Solid(mesh.points, mesh.cells, MAT, mesh.nodes("x-"))
    solid = np.array([True, False, False, True])
    with pytest.raises(ValueError, match="exceeds"):
        Topology(s, 0.4, 1.0, solid=solid)
    with pytest.raises(ValueError, match="overlap"):
        Topology(s, 0.7, 1.0, solid=solid, void=solid)
    opt = Topology(s, 0.7, 1.0, solid=solid)
    initial = opt.density.copy()
    with pytest.raises(ValueError, match="exceeds"):
        opt.seed(np.ones(4))
    with pytest.raises(ValueError, match="masks"):
        opt.seed(np.zeros(4))
    with pytest.raises(ValueError, match="sensitivity"):
        opt.step(np.zeros_like(mesh.points))
    with pytest.raises(ValueError, match="weights"):
        opt.step(np.ones_like(mesh.points), weights=[-1.0])
    assert_array_equal(opt.density, initial)
    assert opt.iteration == 0
