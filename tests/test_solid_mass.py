"""Consistent translational inertia on multiaffine and tapered Hex8 cells."""

from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse

from terra import solid_hex as hx
from terra.mesh import block, tube, wing
from terra.mount import RigidVolume
from terra.solid import Material, Solid

UNIT = Material.isotropic(7e9, 0.3, 1.0)


def _reference(x):
    """Independent fourth-order tensor rule using the three physical tangents."""
    nodes, weights = np.polynomial.legendre.leggauss(4)
    a, b, c = hx._SIGNS.T
    mass = np.zeros((8, 8))
    for i, j, k in product(range(4), repeat=3):
        u, v, w = 1 + a * nodes[i], 1 + b * nodes[j], 1 + c * nodes[k]
        h = u * v * w / 8
        ru = (a * v * w) @ x / 8
        rv = (u * b * w) @ x / 8
        rw = (u * v * c) @ x / 8
        dv = weights[i] * weights[j] * weights[k] * np.cross(ru, rv) @ rw
        mass += np.outer(h, h) * dv
    return mass


def _quadratic(x):
    _, det = hx._check_geometry(x, 0, all_determinants=True)
    return hx._mass_quadratic(det)


@pytest.mark.parametrize("a", [0.5, 0.8])
def test_tapered_kinetic_energy_and_rigid_inertia(a):
    mesh = block((2.0, 2.0, 2.0), (1, 1, 1), origin=(-1.0, -1.0, -1.0))
    x = mesh.points
    x[:, :2] *= 1 + a * x[:, 2:]
    solid = Solid(x, mesh.cells, UNIT, [])
    rigid = RigidVolume(mesh, 1.0)
    assert _quadratic(x[mesh.cells]).all()
    exact = _reference(x[mesh.cells[0]])
    assert_allclose(solid._me[0], exact, rtol=5e-15)
    assert_allclose(solid.M.toarray(), rigid.fluid_inertia.toarray(), rtol=5e-15)
    assert solid.mass == pytest.approx(8 * (1 + a * a / 3), rel=2e-15)
    assert_allclose(rigid.volumes, solid.volumes, rtol=2e-15)
    assert_allclose(solid._me.sum(), solid.mass, rtol=2e-15)
    # det J = (1 + a*zeta)^2. Integrate z^2, then x^2 + z^2 for unit rotation.
    z2 = 8 * (1 / 3 + a * a / 5)
    x2 = 8 * (1 + 2 * a * a + a**4 / 5) / 3
    v = np.zeros_like(x)
    v[:, 0] = x[:, 2]
    assert_allclose(v.ravel() @ (solid.M @ v.ravel()), z2, rtol=3e-15)
    rotation = np.cross([0.0, 1.0, 0.0], x).ravel()
    assert_allclose(rotation @ (rigid.fluid_inertia @ rotation), x2 + z2, rtol=3e-15)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_off_axis_quadratic_coefficient(axis):
    # det J = (1 + 0.4*eta*zeta)(1 + 0.3*zeta). Its quadratic part
    # vanishes on all three central lines, but not on every grid line.
    x = hx._SIGNS.copy()
    x[:, 0] *= 1 + 0.4 * x[:, 1] * x[:, 2]
    x[:, 1] *= 1 + 0.3 * x[:, 2]
    order = [
        np.flatnonzero(np.all(hx._SIGNS == t, axis=1))[0] for t in np.roll(hx._SIGNS, axis, axis=1)
    ]
    x = x[order]
    cells = np.arange(8)[None, :]
    assert _quadratic(x[cells]).all()
    solid = Solid(x, cells, UNIT, [], enhanced=False)
    assert_allclose(solid._me[0], _reference(x), rtol=5e-15)


def test_mixed_mass_rules_density_and_virtual_work():
    mesh = block((2.0, 2.0, 2.0), (2, 1, 1), origin=(0.0, -1.0, -1.0))
    x = mesh.points
    x[x[:, 0] > 1.5, 1:] *= 1.75
    assert _quadratic(x[mesh.cells]).tolist() == [False, True]
    materials = [UNIT, Material.isotropic(3e9, 0.2, 4.0)]
    solid = Solid(x, mesh.cells, materials, mesh.nodes("x-"))
    ref = np.stack([_reference(x[c]) * m.density for c, m in zip(mesh.cells, materials)])
    assert_allclose(solid._me, ref, rtol=6e-15)
    scale = np.array([0.4, 0.7])
    model = solid.scaled(np.ones(2), scale)
    a, w = np.random.default_rng(0).normal(size=(2, *x.shape))
    w[model.fixed] = 0.0
    local = model.element_forces(np.zeros_like(x), a=a).inertia
    assert_allclose(local, (ref @ a[mesh.cells]) * scale[:, None, None], rtol=4e-14, atol=1e-14)
    assert_allclose((w[mesh.cells] * local).sum(), w.ravel() @ (model.M @ a.ravel()), rtol=2e-14)
    assert_allclose(model.mass, (ref.sum(axis=(1, 2)) * scale).sum(), rtol=3e-15)


@pytest.mark.parametrize(
    "mesh",
    [
        block((0.3, 0.04, 0.02), (5, 3, 2)),
        tube(0.06, 0.08, 0.17, (3, 12, 4)),
        wing(0.08, 0.16, 5, (12, 5, 3)),
        wing(0.3048, 1.2192, 0.0, (16, 6, 2)),
    ],
)
def test_multiaffine_cells_keep_original_mass_bytes(mesh):
    x = mesh.points[mesh.cells]
    x -= x.mean(axis=1, keepdims=True)
    assert not _quadratic(x).any()
    det = np.linalg.det(x.swapaxes(-1, -2)[:, None] @ hx._DN)
    original = hx.N.T @ (det[:, :, None] * hx.N)
    rho = 1.225
    solid = Solid(mesh.points, mesh.cells, Material.isotropic(70e9, 0.3, rho), [])
    rigid = RigidVolume(mesh, rho)
    assert solid._me.tobytes() == (original * rho).tobytes()
    assert solid.volumes.tobytes() == det.sum(axis=1).tobytes()
    rows = np.repeat(mesh.cells, 8, axis=1).ravel()
    cols = np.tile(mesh.cells, (1, 8)).ravel()
    m = sparse.coo_matrix(((rho * original).ravel(), (rows, cols))).tocsr()
    expected = sparse.kron(m, sparse.eye(3), format="csr")
    for a in (solid.M, rigid.fluid_inertia):
        for key in ("data", "indices", "indptr"):
            assert getattr(a, key).tobytes() == getattr(expected, key).tobytes()
