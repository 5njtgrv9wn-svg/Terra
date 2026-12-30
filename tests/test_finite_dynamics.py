"""Finite structural time integration, reduction and coupling checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from terra.coupling import Controls, Coupled, Region
from terra.finite_dynamics import FiniteNewmark
from terra.finite_transient import bending, csm3, extension
from terra.materials import Material
from terra.mesh import block
from terra.solid import Newmark, Solid, State

RUBBER = Material.isotropic(1.4e6, 0.4, 1000.0)


def _bar(n=2):
    mesh = block((0.18, 0.05, 0.04), (n, 1, 1))
    return Solid(mesh.points, mesh.cells, RUBBER, mesh.nodes("x-"), enhanced=False)


def _axial():
    mesh = block((1, 1, 1), (1, 1, 1))
    fixed = np.ones_like(mesh.points, dtype=bool)
    fixed[mesh.nodes("x+"), 0] = False
    mat = Material.isotropic(250.0, 0.0, 1.0)
    return Solid(mesh.points, mesh.cells, mat, fixed), mesh.surface("x+")


def test_exact_projected_polynomial_and_consistent_tangent():
    mesh = block((0.3, 0.07, 0.04), (3, 2, 1))
    rng = np.random.default_rng(37)
    points = mesh.points + rng.uniform(-0.003, 0.003, mesh.points.shape)
    axes = Rotation.random(len(mesh.cells), random_state=67).as_matrix()
    ply = Material.orthotropic(12e6, 3e6, 1.4e6, 0.2, 0.15, 0.18, 1e6, 2e6, 3e6, 900)
    solid = Solid(points, mesh.cells, [RUBBER, ply] * 3, mesh.nodes("x-"), orientations=axes)
    dyn = FiniteNewmark(solid, 0.001, modes=5, enrich=2)
    assert len(dyn.basis) == 8
    phi = dyn.basis.reshape(8, -1).T
    assert_allclose(phi.T @ (solid.M @ phi), np.eye(8), atol=1e-12)
    q = rng.normal(size=8)
    q *= 0.4 / (dyn._poly.bounds @ abs(q))
    assert dyn._poly.certified(q)
    u = dyn.expand(q)
    assert_allclose(dyn.coordinates(u), q, atol=1e-15)
    energy, internal, tangent = dyn.elastic(q)
    nodal, matrix = dyn.finite.tangent(u)
    assert_allclose(energy, dyn.finite.energy(u), rtol=1e-12)
    assert_allclose(internal, phi.T @ nodal.ravel(), rtol=1e-10, atol=1e-11)
    assert_allclose(tangent, phi.T @ (matrix @ phi), rtol=1e-9, atol=1e-8)
    direction = rng.normal(size=len(q))
    step = 1e-8
    plus = dyn.elastic(q + step * direction)
    minus = dyn.elastic(q - step * direction)
    assert_allclose((plus[0] - minus[0]) / (2 * step), direction @ internal, rtol=1e-8)
    fd = (plus[1] - minus[1]) / (2 * step)
    assert np.linalg.norm(fd - tangent @ direction) / np.linalg.norm(fd) < 1e-9
    velocity = dyn.expand(direction)
    kinetic, stored = dyn.energy(dyn.initial(u=u, v=velocity))
    assert_allclose(stored, dyn.finite.energy(u), rtol=1e-12)
    assert_allclose(kinetic, 0.5 * velocity.ravel() @ (solid.M @ velocity.ravel()))


def test_invalid_folds_and_large_valid_stretches_in_reduced_space():
    solid, _ = _axial()
    dyn = FiniteNewmark(solid, 0.01, modes=1)
    u = solid.points * [1.20, 0, 0]
    q = dyn.coordinates(u)
    assert not dyn._poly.certified(q)  # fallback to exact cell checks
    assert_allclose(dyn.elastic(q)[0], dyn.finite.energy(u))
    with pytest.raises(ValueError, match="deformed geometry"):
        dyn.elastic(-q)
    with pytest.raises(ValueError, match="deformed geometry"):
        dyn.initial(u=-u)
    with pytest.raises(ValueError, match="deformed geometry"):
        dyn.energy(State(-u, u * 0, u * 0))


@pytest.mark.parametrize("nx", [1, 3])
def test_complete_reduction_reproduces_full_dynamics(nx):
    # Twelve modes use the polynomial, 36 the direct quadrature fallback.
    solid = _bar(nx)
    options = dict(dt=0.0005, alpha=1.3, beta=1e-5)
    full = FiniteNewmark(solid, **options)
    reduced = FiniteNewmark(solid, **options, modes=solid.modes(len(solid.free)))
    assert (reduced._poly is None) == (nx == 3)
    rng = np.random.default_rng(26)
    force = rng.normal(size=solid.points.shape)
    s, t = full.initial(force), reduced.initial(force)
    for _ in range(6):
        force = rng.normal(size=solid.points.shape)
        s, t = full.trial(s, force), reduced.trial(t, force)
        for a, b in zip(vars(s).values(), vars(t).values()):
            assert_allclose(a, b, atol=1e-10, rtol=1e-9)
        assert_allclose(full.energy(s), reduced.energy(t), rtol=1e-10)


@pytest.mark.parametrize("modes", [None, 1])
def test_endpoint_work_identity_and_retry(modes):
    solid, face = _axial()
    dyn = FiniteNewmark(solid, 0.02, alpha=1.2, beta=0.0004, modes=modes)
    f0, f1 = face.pressure(-2.0), face.pressure(-45.0)
    original = dyn.initial(force=f0, u=solid.points * [0.1, 0, 0])
    backup = {name: field.copy() for name, field in vars(original).items()}
    result = dyn.trial(original, f1)
    dyn.trial(original, 0.4 * f1)
    repeated = dyn.trial(original, f1)
    for name, field in vars(result).items():
        assert_array_equal(field, getattr(repeated, name))
        assert_array_equal(backup[name], getattr(original, name))
    work = dyn.work(original, result, f0, f1)
    assert work["damping_J"] > 0
    assert abs(work["equilibrium_defect_J"]) < 1e-10
    assert abs(work["quadrature_defect_J"]) > 1e-8
    assert_allclose(work["energy_defect_J"], work["quadrature_defect_J"], atol=1e-10)
    # Cubic elastic forces integrate exactly along the displacement chord
    # using Simpson's rule. This is independent of endpoint equilibrium.
    mi = dyn.finite.internal
    midpoint = 0.5 * (original.u + result.u)
    mean = (mi(original.u) + 4 * mi(midpoint) + mi(result.u)) / 6
    assert_allclose(work["elastic_change_J"], np.sum(mean * (result.u - original.u)))


def test_time_reversal_linear_limit_and_static_rest():
    solid, face = _axial()
    dyn = FiniteNewmark(solid, 0.017, modes=1)
    force = face.pressure(-40)
    u = solid.points * [0.12, 0, 0]
    rest_load = dyn.finite.internal(u)
    rest = dyn.initial(rest_load, u=u)
    assert_allclose(dyn.trial(rest, rest_load).u, u, atol=1e-14)
    released = dyn.initial(u=u)
    endpoint = dyn.trial(released, force)
    reverse = State(endpoint.u, -endpoint.v, endpoint.a)
    recovered = dyn.trial(reverse, force * 0)
    assert_allclose(recovered.u, released.u, atol=2e-12)
    assert_allclose(recovered.v, -released.v, atol=2e-10)
    tiny = 1.0e-8 * force
    compatible = Solid(solid.points, solid.cells, solid.materials, solid.fixed, enhanced=False)
    linear = Newmark(compatible, dyn.dt)
    response = dyn.trial(dyn.initial(), tiny)
    assert_allclose(response.u, linear.trial(linear.initial(), tiny).u, rtol=1e-8, atol=1e-20)


def test_rigid_motion_with_no_supports():
    base = _bar()
    solid = Solid(base.points, base.cells, RUBBER, [])
    dyn = FiniteNewmark(solid, 0.0001, atol=1.0e-9)
    rotation = Rotation.from_rotvec([1, 2, -0.6]).as_matrix()
    u = solid.points @ rotation.T - solid.points
    v = np.broadcast_to([0.33, 0.2, -0.1], u.shape)
    state = dyn.initial(u=u, v=v)
    new = dyn.trial(state, u * 0)
    assert_allclose(new.u, u + dyn.dt * v, atol=1e-15)
    assert_allclose(new.v, v, atol=1e-11)
    assert dyn.energy(new)[1] < 1e-21


def test_transient_extension_converges_at_second_order():
    low, medium, high = (extension(n) for n in (24, 48, 96))
    reduced = extension(96, modes=1)
    for name in ("max_stretch_error", "max_velocity_error_m_s", "peak_relative_energy_error"):
        assert 3.8 < low[name] / medium[name] < 4.1
        assert 3.8 < medium[name] / high[name] < 4.1
        assert_allclose(reduced[name], high[name], atol=1e-11)


def test_bending_enrichment_and_gravity_release():
    report = bending(steps=40)
    plain, corrected = report["runs"][-2:]
    assert plain["relative_trace_error_xz"][1] > 0.5
    assert corrected["relative_trace_error_xz"][1] < 0.04
    assert corrected["relative_trace_error_xz"][0] < 0.1
    coarse = csm3((35, 2), dt=0.01, trace=True)
    assert coarse["peak_energy_defect_over_peak_work"] < 0.001
    assert 1.15 < coarse["frequency_Hz"] < 1.35
    assert 0.045 < coarse["amplitude_m"][1] < 0.06
    cycle = np.asarray(coarse["samples"])
    assert_allclose(0.5 * np.ptp(cycle[:, 1:], axis=0), coarse["amplitude_m"])
    assert_allclose(1.0 / np.ptp(cycle[:, 0]), coarse["frequency_Hz"])


class Piston:
    """One inertial fluid column with a single implicit marker."""

    def __init__(self, dt):
        self.dt = dt
        self.mass = 0.67
        self.step, self.v, self.a = 0, 0.0, 0.0
        self.pending = None

    def trial(self, positions, velocities, areas):
        acceleration = (2.0 / self.dt) * (velocities - self.v) - self.a
        self.pending = velocities.copy(), acceleration
        return -self.mass * acceleration

    def rollback(self):
        self.pending = None

    def commit(self):
        self.v, self.a = self.pending
        self.pending = None
        self.step += 1


def test_coupled_against_monolithic_cubic_and_rollback():
    solid, face = _axial()
    dt = 0.02
    flow = Piston(dt)
    force = face.pressure(-60.0)
    initial = FiniteNewmark(solid, dt).initial()
    region = Region("piston", flow, face)
    broken = Coupled(FiniteNewmark(solid, dt, max_iter=1), initial, [region])
    with pytest.raises(RuntimeError, match="residual"):
        broken.advance(force)
    assert flow.pending is None and flow.step == broken.step == 0
    assert broken.state is initial
    controls = Controls(rtol=1e-10, force_atol=1e-10, velocity_atol=1e-12)
    joint = Coupled(FiniteNewmark(solid, dt, modes=1), initial, [region], controls=controls)
    h = dt / 2
    u = v = a = 0.0
    for step in range(1, 13):
        out = joint.advance(force)
        predictor = u + dt * v + h * h * a

        def residual(x, predicted=predictor):
            inertia = (1 / 3 + flow.mass) * (x - predicted) / h**2
            elastic = 125 * ((1 + x) ** 3 - (1 + x))
            return inertia + elastic - 60

        u = brentq(residual, -0.45, 0.9, xtol=1e-14)
        acc = (u - predictor) / h**2
        v, a = v + h * (a + acc), acc
        assert out.step == flow.step == step
        assert len(out.history) >= 2
        assert_allclose((face.H @ out.state.u)[0, 0], u, atol=1e-10)
        assert_allclose((face.H @ out.state.v)[0, 0], v, atol=1e-9)


def test_controls_modes_and_support_validation():
    solid = _bar(1)
    for kwargs in (
        dict(alpha=-1),
        dict(max_iter=0),
        dict(rtol=1),
        dict(atol=-1e-10),
        dict(enrich=1),
        dict(modes=1, enrich=2),
        dict(enrich=True),
    ):
        with pytest.raises(ValueError):
            FiniteNewmark(solid, 0.01, **kwargs)
    dyn = FiniteNewmark(solid, 0.1)
    with pytest.raises(ValueError, match="supports"):
        dyn.initial(v=np.ones_like(solid.points))
    hz, basis = solid.modes(2)
    with pytest.raises(ValueError, match="basis"):
        FiniteNewmark(solid, 0.01, modes=(hz * 1.2, basis))
