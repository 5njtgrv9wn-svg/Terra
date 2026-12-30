"""Patch, exact solution, discrete energy and vibration checks for Terra."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra.mesh import block
from terra.solid import Material, Newmark, Solid

MAT = Material.isotropic(70.0e9, 0.3, 2700.0)


def _voigt(tensor):
    return tensor[[0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]


@pytest.mark.parametrize("enhanced", [False, True, "centered"])
def test_rigid_motion_and_warped_affine_patch(enhanced):
    mesh = block((1.0, 0.8, 1.4), (2, 2, 2))
    x = mesh.points + np.random.default_rng(43).uniform(-0.04, 0.04, mesh.points.shape)
    s = Solid(x, mesh.cells, MAT, [], enhanced=enhanced)
    rigid = np.cross(np.array([0.01, 0.02, -0.01]), x) + [0.01, -0.01, 0.005]
    assert np.abs(s.fields(rigid).strain).max() < 1.0e-15
    grad = np.array([[2, 3, 1], [-2, -1, 3], [4, 0, 1]]) * 1.0e-4
    u = x @ grad.T + [0.001, 0.002, -0.003]
    eps = 0.5 * (grad + grad.T)
    shear = MAT.E / (2.0 * (1.0 + MAT.nu))
    lam = 2.0 * shear * MAT.nu / (1.0 - 2.0 * MAT.nu)
    sigma = 2.0 * shear * eps + lam * np.trace(eps) * np.eye(3)
    strain, stress, weights = s.gauss(u)
    assert np.max(np.abs(strain - _voigt(eps) * [1, 1, 1, 2, 2, 2])) < 1.0e-16
    assert np.max(np.abs(stress - _voigt(sigma))) < 1.0e-5
    fields = s.fields(u)
    assert np.max(np.abs(fields.principal - np.linalg.eigvalsh(sigma)[::-1])) < 1.0e-5
    dev = sigma - np.trace(sigma) / 3.0 * np.eye(3)
    assert_allclose(fields.von_mises, np.sqrt(1.5 * (dev**2).sum()))
    assert_allclose(fields.energy, 0.5 * (eps * sigma).sum() * weights.sum(axis=1))
    internal = (s.K @ u.ravel()).reshape(-1, 3)
    assert_allclose(internal[mesh.indices[1, 1, 1]], 0.0, atol=1.0e-5)
    assert_allclose(internal.sum(axis=0), 0.0, atol=1.0e-5)
    assert_allclose(np.cross(x, internal).sum(axis=0), 0.0, atol=1.0e-5)


@pytest.mark.parametrize("enhanced", [False, True, "centered"])
def test_consistent_mass_and_rank(enhanced):
    mesh = block((1.0, 2.0, 3.0), (1, 1, 1))
    s = Solid(mesh.points, mesh.cells, MAT, [], enhanced=enhanced)
    same = (mesh.points[:, None] == mesh.points[None]).sum(axis=2)
    expected = (MAT.density * 6.0 / 216.0) * np.kron(2.0**same, np.eye(3))
    assert_allclose(s.M.toarray(), expected, rtol=1.0e-14)
    assert_allclose(s.mass, MAT.density * 6.0)
    k = s.K.toarray()
    assert_allclose(k.T, k)
    assert np.linalg.matrix_rank(k) == 18  # only six rigid-body modes


def test_oriented_composite_and_per_cell_materials():
    mesh = block((2.0, 1.0, 1.0), (2, 1, 1))
    lamina = Material.orthotropic(
        135.0e9, 9.0e9, 8.0e9, 0.3, 0.4, 0.25, 5.0e9, 3.0e9, 4.0e9, 1600.0
    )
    # A general 3D rotation with both in-plane and through-thickness components.
    q, _ = np.linalg.qr([[1.0, 1.0, 3.0], [2.0, 3.0, 1.0], [3.0, 2.0, 1.0]])
    q[:, 2] *= np.sign(np.linalg.det(q))
    frames = np.stack([q, np.eye(3)])
    s = Solid(mesh.points, mesh.cells, [lamina, MAT], [], orientations=frames)
    eps = q @ np.diag([1.0, -0.3, -0.25]) @ q.T * 1.0e-4
    expected = 135.0e9 * 1.0e-4 * np.outer(q[:, 0], q[:, 0])
    fields = s.fields(mesh.points @ eps.T)
    assert_allclose(fields.stress[0], _voigt(expected), rtol=1.0e-11)
    assert_allclose(fields.stress[1], MAT.stiffness() @ fields.strain[1])
    assert_allclose(s.mass, 4300.0)
    with pytest.raises(ValueError, match="right handed"):
        Solid(mesh.points, mesh.cells, lamina, [], orientations=-np.eye(3))


def test_uniform_tension_elastic_energy_and_reactions():
    mesh = block((0.5, 0.07, 0.11), (5, 2, 2))
    s = Solid(mesh.points, mesh.cells, MAT, mesh.points == 0.0)
    sigma = 2.0e6
    force = mesh.surface("x+").pressure(-sigma)
    u = s.static(force)
    expected = (sigma / MAT.E) * mesh.points * [1.0, -MAT.nu, -MAT.nu]
    assert_allclose(u, expected, rtol=1.0e-11, atol=1.0e-17)
    assert_allclose(s.fields(u).energy.sum(), 0.5 * (u * force).sum(), rtol=1.0e-11)
    reaction = s.reactions(u, force)
    assert_allclose((reaction + force).sum(axis=0), 0.0, atol=1.0e-7)
    assert_allclose(np.cross(s.points, reaction + force).sum(axis=0), 0.0, atol=1.0e-7)
    assert_allclose(s.residual(u, force)[~s.fixed], 0.0, atol=1.0e-7)
    assert_allclose(s.static(2.0 * force), 2.0 * u)


def test_pure_bending_one_cell_thick_recovers_stress_and_work():
    # For nu=0, exact 3D pure bending has ux=-kappa*x*z and uz=kappa*x^2/2.
    # Linear traction on the end face integrates to +/-M/(2*h) at its corners.
    length, width, h = 0.6, 0.04, 0.02
    mesh = block((length, width, h), (6, 1, 1), origin=(0.0, 0.0, -0.5 * h))
    material = Material.isotropic(MAT.E, 0.0, MAT.density)
    s = Solid(mesh.points, mesh.cells, material, mesh.nodes("x-"))
    moment = 4.0
    inertia = width * h**3 / 12.0
    kappa = moment / (MAT.E * inertia)
    force = np.zeros_like(mesh.points)
    end = mesh.nodes("x+")
    force[end, 0] = -np.sign(mesh.points[end, 2]) * moment / (2.0 * h)
    u = s.static(force)
    x, _, z = mesh.points.T
    assert_allclose(u[:, 0], -kappa * x * z, rtol=1.0e-9)
    assert_allclose(u[:, 2], 0.5 * kappa * x**2, rtol=1.0e-9)
    fields = s.fields(u)
    assert_allclose(fields.energy.sum(), moment**2 * length / (2.0 * MAT.E * inertia))
    assert_allclose(fields.peak_von_mises, 0.5 * h * MAT.E * kappa / np.sqrt(3.0))
    # Through-thickness averaging can hide equal opposing stresses.
    assert np.max(fields.von_mises) < 1.0e-8 * fields.peak_von_mises.max()


def test_first_bending_frequency_slender_cantilever():
    length, width, h = 1.0, 0.04, 0.02
    mesh = block((length, width, h), (24, 2, 1))
    s = Solid(
        mesh.points, mesh.cells, Material.isotropic(MAT.E, 0.0, MAT.density), mesh.nodes("x-")
    )
    hz, shapes = s.modes(3)
    # First cosh(lambda)*cos(lambda)+1=0 root for a uniform clamped-free beam.
    exact = (
        1.875104068711961**2
        / (2.0 * np.pi * length**2)
        * np.sqrt(MAT.E * h**2 / (12.0 * MAT.density))
    )
    assert abs(hz[0] / exact - 1.0) < 0.01
    phi = shapes.reshape(len(hz), -1).T
    assert_allclose(phi.T @ (s.M @ phi), np.eye(len(hz)), atol=1.0e-10)
    assert not shapes[:, s.fixed].any()
    assert np.all(np.diff(hz) > 0.0)


def _oscillator():
    mesh = block((0.3, 0.12, 0.07), (3, 1, 1))
    return Solid(mesh.points, mesh.cells, MAT, mesh.nodes("x-"))


@pytest.mark.parametrize("reduced", [False, True])
def test_newmark_discrete_frequency_energy_and_order(reduced):
    s = _oscillator()
    freq, phi = s.modes(3)
    omega = 2.0 * np.pi * freq[0]
    u0 = 1.0e-4 * phi[0]
    errors = []
    for n in (5, 10, 20):
        step = 0.25 / (freq[0] * n)
        dyn = Newmark(s, step, modes=(freq, phi) if reduced else None)
        state = dyn.initial(u=u0)
        e0 = sum(dyn.energy(state))
        for _ in range(n):
            state = dyn.trial(state, np.zeros_like(u0))
        angle = n * 2.0 * np.arctan(0.5 * omega * step)
        assert_allclose(sum(dyn.energy(state)), e0, rtol=1.0e-9)
        assert_allclose(state.u, np.cos(angle) * u0, atol=1.0e-13)
        assert_allclose(state.v, -omega * np.sin(angle) * u0, atol=1.0e-10)
        errors.append(np.linalg.norm(state.u) / np.linalg.norm(u0))
    assert np.min(np.array(errors[:-1]) / errors[1:]) > 3.9


@pytest.mark.parametrize("reduced", [False, True])
def test_newmark_endpoint_work_damping_and_repeated_trials(reduced):
    s = _oscillator()
    dyn = Newmark(s, 1.0e-5, alpha=50.0, beta=1.0e-7, modes=3 if reduced else None)
    f = np.random.default_rng(74).normal(size=s.points.shape)
    start = dyn.initial(force=f)
    snapshot = start.a.copy()
    end = dyn.trial(start, 2.0 * f)
    dyn.trial(start, -f)
    repeat = dyn.trial(start, 2.0 * f)
    assert_array_equal(start.a, snapshot)
    for name in ("u", "v", "a"):
        assert_array_equal(getattr(end, name), getattr(repeat, name))
    vbar = 0.5 * (start.v + end.v).ravel()
    c = dyn.alpha * s.M + dyn.beta * s.K
    work = dyn.dt * vbar @ (1.5 * f.ravel() - c @ vbar)
    assert_allclose(sum(dyn.energy(end)) - sum(dyn.energy(start)), work, rtol=1.0e-9)
    if not reduced:
        defect = s.residual(end.u, 2.0 * f, end.v, end.a, dyn.alpha, dyn.beta)
        assert_allclose(defect[~s.fixed], 0.0, atol=1.0e-12)


def test_interior_jacobian_and_degenerate_connectivity():
    mesh = block((2.0, 2.0, 2.0), (1, 1, 1), (-1.0, -1.0, -1.0))
    a, b, c = mesh.points.T
    # det J = (a - 1/4)^2 - .05^2. Corners, centre and all Gauss points
    # have positive determinant, but a narrow interior fold invalidates it.
    points = np.stack([(a - 0.25) * b + 0.05 * c, 0.05 * b + (a - 0.25) * c, a], axis=1)
    with pytest.raises(ValueError, match="Jacobian"):
        Solid(points, mesh.cells, MAT, [])
    points[:, 1] -= 0.1 * b  # determinant now (a - 1/4)^2 + .05^2
    s = Solid(points, mesh.cells, MAT, [])
    assert_allclose(s.volumes, 8.0 * (1.0 / 3.0 + 0.25**2 + 0.05**2))
    with pytest.raises(ValueError, match="Jacobian"):
        Solid(-mesh.points, mesh.cells, MAT, [])
    with pytest.raises(ValueError, match="repeated"):
        Solid(mesh.points, np.tile(mesh.cells, (2, 1)), MAT, [])


def test_constraints_bad_modes_and_nonfinite_fields():
    mesh = block((1.0, 1.0, 1.0), (1, 1, 1))
    with pytest.raises(ValueError, match="rigid"):
        Solid(mesh.points, mesh.cells, MAT, [0, 1]).static(mesh.points)
    points = np.vstack((mesh.points, mesh.points + [2.0, 0.0, 0.0]))
    cells = np.vstack((mesh.cells, mesh.cells + 8))
    with pytest.raises(ValueError, match="disconnected"):
        Solid(points, cells, MAT, mesh.nodes("x-")).modes(1)
    s = _oscillator()
    hz, shapes = s.modes(3)
    with pytest.raises(ValueError, match="basis"):
        Newmark(s, 1.0e-4, modes=(1.01 * hz, shapes))
    with pytest.raises(ValueError, match="mass"):
        Newmark(s, 1.0e-4, modes=(hz, 2.0 * shapes))
    with pytest.raises(ValueError, match="supports"):
        Newmark(s, 1.0e-4).initial(u=np.ones_like(s.points))
    with pytest.raises(ValueError, match="finite"):
        s.static(np.full_like(s.points, np.nan))


def test_virtual_work_and_rotated_laminate_covariance():
    mesh = block((0.8, 0.3, 0.1), (4, 2, 2))
    rng = np.random.default_rng(82)
    x = mesh.points + rng.uniform(-0.005, 0.005, size=mesh.points.shape)
    ply = Material.orthotropic(140.0e9, 10.0e9, 7.0e9, 0.31, 0.4, 0.22, 5.0e9, 3.0e9, 4.0e9, 1600.0)
    layer = mesh.points[mesh.cells, 2].mean(axis=1)
    theta = np.deg2rad(np.where(layer < 0.05, 25.0, -35.0))
    frames = np.array(
        [
            [[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]]
            for t in theta
        ]
    )
    supports = mesh.nodes("x-")
    s = Solid(x, mesh.cells, ply, supports, orientations=frames)
    force = rng.standard_normal(x.shape)
    u = s.static(force)
    virtual = rng.standard_normal(x.shape)
    virtual[s.fixed] = 0.0
    delta_strain, _, _ = s.gauss(virtual)
    _, stress, weights = s.gauss(u)
    external = np.sum(force * virtual)
    internal = np.einsum("eqi,eqi,eq->", delta_strain, stress, weights)
    assert_allclose(internal, external, rtol=1.0e-9)

    # Re-express geometry, material frames and forces in another Cartesian
    # frame. Displacements rotate with it. Energy and principal stresses agree.
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, 2] *= np.sign(np.linalg.det(q))
    other = Solid(x @ q.T, mesh.cells, ply, supports, orientations=q @ frames)
    rotated = other.static(force @ q.T)
    assert_allclose(rotated, u @ q.T, rtol=1.0e-8, atol=1.0e-17)
    a, b = s.fields(u), other.fields(rotated)
    assert_allclose(a.energy, b.energy, rtol=1.0e-9)
    assert_allclose(a.principal, b.principal, rtol=1.0e-9, atol=1.0e-7)


def test_complete_modal_reduction_reconstructs_forced_direct_motion():
    mesh = block((0.4, 0.2, 0.1), (1, 1, 1))
    s = Solid(mesh.points, mesh.cells, MAT, mesh.nodes("x-"))
    direct = Newmark(s, 2.0e-5, alpha=10.0, beta=5.0e-7)
    complete = Newmark(s, direct.dt, alpha=direct.alpha, beta=direct.beta, modes=len(s.free))
    rng = np.random.default_rng(91)
    u = 1.0e-6 * rng.standard_normal(s.points.shape)
    v = 1.0e-4 * rng.standard_normal(s.points.shape)
    u[s.fixed], v[s.fixed] = 0.0, 0.0
    force = rng.standard_normal(s.points.shape)
    a = direct.initial(force, u, v)
    b = complete.initial(force, u, v)
    for _ in range(8):
        force = rng.standard_normal(s.points.shape)
        a, b = direct.trial(a, force), complete.trial(b, force)
        for field in ("u", "v", "a"):
            left, right = getattr(a, field), getattr(b, field)
            assert np.linalg.norm(left - right) < 1.0e-9 * np.linalg.norm(left)


@pytest.mark.parametrize("modes", [None, 6])
def test_mixed_interval_and_endpoint_forces_obey_momentum_and_energy(modes):
    """Use the physical midpoint equations without Newmark's acceleration history."""
    m = block((0.3, 0.1, 0.04), (3, 2, 1))
    s = Solid(m.points, m.cells, MAT, m.nodes("x-"))
    d = Newmark(s, 1.6e-5, alpha=8.0, beta=5e-7, modes=modes)
    rng = np.random.default_rng(558)

    def force():
        return rng.normal(size=s.points.shape)

    left, previous = force(), force()
    state = d.initial(force=left + previous)
    proj = np.eye(s.points.size)[s.free] if modes is None else d._phi
    damping = d.alpha * s.M + d.beta * s.K
    for _ in range(18):
        right, held = force(), force()
        step = d.trial_interval(state, right + held, held - previous)
        v = (step.v + state.v).ravel() / 2
        x = (step.u + state.u).ravel() / 2
        increment = (step.u - state.u).ravel()
        load = (held + (left + right) / 2).ravel()
        residual = s.M @ ((step.v - state.v).ravel() / d.dt) + damping @ v + s.K @ x - load
        assert_allclose(proj @ residual, 0, atol=1e-10)
        assert_allclose(increment, d.dt * v, atol=1e-19)
        assert_allclose(
            sum(d.energy(step)) - sum(d.energy(state)),
            load @ increment - d.dt * v @ (damping @ v),
            rtol=2e-10,
            atol=1e-19,
        )
        endpoint = s.M @ step.a.ravel() + damping @ step.v.ravel() + s.K @ step.u.ravel()
        assert_allclose(proj @ (endpoint - (right + held).ravel()), 0, atol=1e-10)
        state, left, previous = step, right, held
