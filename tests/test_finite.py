"""Independent kinematic, virtual work, tangent and dead-load checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.spatial.transform import Rotation

from terra.finite import Finite
from terra.finite_csm import model, study
from terra.materials import Material, get_material
from terra.mesh import block
from terra.solid import Solid

MAT = Material.isotropic(1.4e6, 0.4, 1.0e3)
ROTATION = Rotation.from_rotvec([1.4, -1.9, 0.35]).as_matrix()


def _warped():
    mesh = block((1, 0.8, 1.4), (2, 2, 2))
    x = mesh.points + np.random.default_rng(15).uniform(-0.035, 0.035, mesh.points.shape)
    return mesh, x


def test_rigid_finite_rotation_and_warped_affine_patch():
    mesh, x = _warped()
    finite = Finite(Solid(x, mesh.cells, MAT, []))
    rigid = x @ ROTATION.T - x + [0.2, -0.1, 0.35]
    assert np.max(np.abs(finite.gauss(rigid).E)) < 4e-15
    assert np.max(np.abs(finite.internal(rigid))) < 5e-9
    assert finite.energy(rigid) < 1e-22
    f = np.array([[1.04, 0.11, -0.04], [0.01, 0.97, 0.1], [0.02, 0.04, 0.98]])
    u = x @ f.T - x
    green = 0.5 * (f.T @ f - np.eye(3))
    mu, lam = 0.5e6, 2.0e6
    second = 2 * mu * green + lam * np.trace(green) * np.eye(3)
    state = finite.gauss(u)
    assert_allclose(state.F - f, 0, atol=1e-15)
    assert_allclose(state.E - green, 0, atol=1e-15)
    assert_allclose(state.S - second, 0, atol=3e-9)
    assert_allclose(state.cauchy - f @ second @ f.T / np.linalg.det(f), 0, atol=4e-9)
    internal = finite.internal(u)
    assert_allclose(internal[mesh.indices[1, 1, 1]], 0, atol=1e-9)
    assert_allclose(internal.sum(axis=0), 0, atol=1e-9)
    assert_allclose(np.cross(x + u, internal).sum(axis=0), 0, atol=1e-9)
    assert_allclose(finite.energy(u), 0.5 * np.sum(green * second) * state.weights.sum())
    moved = (x + u) @ ROTATION.T - x + [0.1, -0.7, 0.12]
    assert_allclose(finite.energy(moved), finite.energy(u), rtol=1e-13)
    assert_allclose(finite.internal(moved), internal @ ROTATION.T, atol=4e-9)


def test_3d_virtual_work_and_consistent_tangent():
    mesh, x = _warped()
    rng = np.random.default_rng(46)
    axes = Rotation.random(len(mesh.cells), random_state=42).as_matrix()
    materials = [MAT, get_material("im7-8552")] * 4
    solid = Solid(x, mesh.cells, materials, [], orientations=axes, enhanced=False)
    scale = np.tile([1.0, 1.0e-4], 4)
    finite = Finite(solid.scaled(scale, np.ones(len(mesh.cells))))
    zero, k0 = finite.tangent(np.zeros_like(x))
    assert_array_equal(zero, 0.0)
    assert_allclose(k0.toarray(), finite.solid.K.toarray(), atol=1e-8, rtol=1e-13)
    u, v = 0.08 * x + rng.normal(scale=0.015, size=x.shape), rng.normal(size=x.shape)
    nodal, k = finite.tangent(u)
    assert sparse.isspmatrix_csr(k)
    assert_allclose(k.toarray(), k.T.toarray(), atol=1e-8)
    assert_array_equal(nodal, finite.internal(u))
    h = 1e-6
    work = (finite.energy(u + h * v) - finite.energy(u - h * v)) / (2 * h)
    assert_allclose(work, np.sum(v * nodal), rtol=1e-8)
    fd = (finite.internal(u + h * v) - finite.internal(u - h * v)) / (2 * h)
    kv = (k @ v.ravel()).reshape(-1, 3)
    assert np.linalg.norm(kv - fd) / np.linalg.norm(kv) < 1e-9


@pytest.mark.parametrize("steps", [1, 4])
def test_uniaxial_dead_load_matches_exact_affine_solution(steps):
    # With transverse second Piola stresses zero, E22 and E33 are -nu E11.
    mesh = block((0.5, 0.07, 0.11), (4, 2, 2))
    solid = Solid(mesh.points, mesh.cells, MAT, mesh.points == 0)
    finite = Finite(solid)
    stretch = 1.21
    strain = 0.5 * (stretch**2 - 1.0)
    lateral = np.sqrt(1 - 2 * MAT.nu * strain)
    expected = mesh.points * (np.array([stretch, lateral, lateral]) - 1.0)
    force = mesh.surface("x+").pressure(-stretch * MAT.E * strain)
    guess = 0.3 * expected
    original = guess.copy()
    solution = finite.static(force, initial=guess, steps=steps, rtol=1e-11)
    assert_array_equal(guess, original)
    assert_allclose(solution, expected, atol=1e-12, rtol=1e-10)
    residual = finite.internal(solution) - force
    assert np.linalg.norm(residual[~solid.fixed]) <= 1e-11 * (1 + np.linalg.norm(force))
    assert_allclose((residual + force).sum(axis=0), 0, atol=1e-10)
    assert_allclose(np.linalg.det(finite.gauss(solution).F), stretch * lateral**2)
    assert_allclose(finite.energy(solution), 0.5 * MAT.E * strain**2 * solid.volumes.sum())


def test_projection_on_plane_strain_subspace():
    # Tie the in-plane motion of the two z faces and constrain z motion.
    mesh = block([0.35, 0.02, 1], [5, 2, 1])
    finite = Finite(Solid(mesh.points, mesh.cells, MAT, []))
    ids = mesh.indices[:, :, 0].size
    p = sparse.kron(sparse.eye(ids), np.tile(np.eye(3, 2), (2, 1)), format="csr")
    rng = np.random.default_rng(92)
    a, v = rng.normal(size=(2, 2 * ids))
    u = (p @ (0.0002 * a)).reshape(-1, 3)
    field = finite.gauss(u)
    assert np.max(abs(field.E[..., 2, :])) < 1e-16
    assert np.max(abs(field.S[..., 2, 2])) > 1
    _, k = finite.tangent(u)
    h = 1e-8
    du = (p @ (h * v)).reshape(-1, 3)
    fd = p.T @ (finite.internal(u + du) - finite.internal(u - du)).ravel() / (2 * h)
    kv = (p.T @ k @ p) @ v
    assert np.linalg.norm(kv - fd) / np.linalg.norm(kv) < 1e-9


def test_interior_fold_even_with_positive_gauss_jacobians():
    mesh = block([2.0] * 3, [1] * 3, [-1.0] * 3)
    a, b, c = mesh.points.T
    # det(F) = (a - 1/4)^2 - .05^2 is negative in an interior slice.
    current = np.column_stack(((a - 0.25) * b + 0.05 * c, 0.05 * b + (a - 0.25) * c, a))
    finite = Finite(Solid(mesh.points, mesh.cells, MAT, []))
    with pytest.raises(ValueError, match="deformed geometry"):
        finite.tangent(current - mesh.points)
    with pytest.raises(ValueError, match="deformed geometry"):
        finite.internal(-mesh.points)


def test_newton_rejects_bad_supports_and_unconverged_states():
    mesh = block((0.2, 0.05, 0.07), (3, 1, 1))
    finite = Finite(Solid(mesh.points, mesh.cells, MAT, mesh.nodes("x-")))
    force = mesh.surface("x+").pressure(-1e5)
    with pytest.raises(RuntimeError, match="residual"):
        finite.static(force, max_iter=1)
    with pytest.raises(ValueError, match="supports"):
        finite.static(force, np.ones_like(force))
    with pytest.raises(ValueError, match="rigid-body"):
        Finite(Solid(mesh.points, mesh.cells, MAT, [])).static(force)
    for bad in (dict(steps=0), dict(max_iter=True), dict(rtol=-1.0), dict(atol=np.nan)):
        with pytest.raises(ValueError):
            finite.static(force, **bad)


def test_csm_geometry_gravity_and_coarse_equilibria():
    finite, force, tip = model("CSM1", (18, 2))
    solid = finite.solid
    assert_allclose(solid.points[tip, :2], [[0.6, 0.2], [0.6, 0.2]])
    root = solid.points[solid.fixed[:, 0], :2]
    assert_allclose(np.linalg.norm(root - 0.2, axis=1), 0.05)
    assert_allclose(force.sum(axis=0), [0, -2 * solid.mass, 0])
    results = study(((35, 2), (70, 4)))
    first, second = [row["meshes"][-1] for row in results.values()]
    assert np.all(np.asarray(first["tip_m"]) < second["tip_m"])
    for case in results.values():
        coarse, fine = case["meshes"]
        # These inexpensive grids remain visibly stiff. Each component must
        # move toward the published values when both mesh counts double.
        assert np.all(np.abs(fine["error_pct"]) < np.abs(coarse["error_pct"]))
        assert max(np.abs(fine["error_pct"])) < 14
        for row in (coarse, fine):
            assert max(row["tip_m"]) < 0
            assert row["min_gauss_det_F"] > 0.9
            assert row["through_depth_mismatch_m"] < 1e-11
            assert row["free_residual_N"] <= row["residual_tolerance_N"]
            assert_allclose(row["net_force_N"], 0, atol=1e-8)
            assert_allclose(row["net_moment_Nm"], 0, atol=1e-8)
