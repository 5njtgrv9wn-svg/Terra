"""Finite-rotation cantilever mechanics, using only dry and manufactured loads."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg

from terra.beam_rotation import RotatingBeam
from terra.beam_wing import BeamDynamics, beam_case

CASE = Path(__file__).resolve().parents[1] / "cases/beam-wing.json"


def setup_beam(*, count=4, displaced=True, damping=0.0):
    config = json.loads(CASE.read_text())
    del config["kind"]
    config.update(
        beam_shapes=count,
        modal_damping=damping,
        displaced_mass=displaced,
        wall="diffuse" if displaced else "sharp",
    )
    c, b, k, damp = beam_case(config)
    mesh = c.structural_geometry
    return c, mesh, b, k, damp


def example(beam):
    k = beam.count
    q = np.zeros(2 * k)
    q[:2] = 0.49, -0.054
    q[k : k + 2] = 0.33, 0.09
    return q


@pytest.mark.parametrize("displaced", [False, True])
def test_rest_limit_matrices_and_tiny_trial(displaced):
    spec = setup_beam(displaced=displaced, damping=0.01)
    linear = BeamDynamics(*spec)
    dyn = RotatingBeam(*spec)
    zero = dyn.initial()
    for field in (zero.u, zero.v, zero.a, zero.q, zero.qv, zero.qa):
        assert not np.any(field)
    J = dyn.jacobian(zero.q)
    np.testing.assert_allclose(J, linear.phi, atol=3e-13)
    M, g = dyn.inertia(zero.q, zero.qv)
    np.testing.assert_allclose(M, linear.M, atol=2e-14)
    np.testing.assert_allclose(dyn.inertia(zero.q, zero.qv, dry=True)[0], linear.dry_M, atol=2e-14)
    assert not g.any()
    for name in ("C", "K", "M_displaced", "frequencies"):
        np.testing.assert_allclose(getattr(dyn, name), getattr(linear, name))
    force = np.random.default_rng(34).normal(size=zero.u.shape) * 1e-5
    exact = linear.trial(zero, force)
    trial = dyn.trial(zero, force)
    np.testing.assert_allclose(trial.qa, exact.qa, rtol=1e-7, atol=2e-13)
    np.testing.assert_allclose(trial.u, exact.u, atol=2e-17)


def direct_frame(d, y, q):
    """Separate two-mode analytic slopes and direct quadrature to every station."""
    length = d.beam.span
    x, w = np.polynomial.legendre.leggauss(64)
    lam = np.array([1.875104068711961, 4.694091132974175])
    eta = (np.cosh(lam) + np.cos(lam)) / (np.sinh(lam) + np.sin(lam))

    def beta(Y):
        xi = Y[..., None] * lam / length
        slope = (np.sinh(xi) + np.sin(xi) - eta * (np.cosh(xi) - np.cos(xi))) * lam / length
        return (d.beam.chord / 2) * (slope @ q[:2])

    at_quadrature = beta(y[:, None] * (x + 1) / 2)
    axis = np.column_stack(
        (
            np.full_like(y, d.beam.axis),
            y * (np.cos(at_quadrature) @ w) / 2,
            -y * (np.sin(at_quadrature) @ w) / 2,
        )
    )
    bend = beta(y)
    twist = np.sin(np.pi * y[:, None] * np.array([0.5, 1.5]) / length) @ q[d.count : d.count + 2]
    sb, cb = np.sin(bend), np.cos(bend)
    st, ct = np.sin(twist), np.cos(twist)
    tangent = np.column_stack((np.zeros_like(y), cb, -sb))
    chord = np.column_stack((ct, -sb * st, -cb * st))
    return axis, chord, tangent, np.cross(chord, tangent)


def test_material_arc_and_section_orientation():
    c, mesh, *args = setup_beam()
    d = RotatingBeam(c, mesh, *args)
    q = example(d)
    z = np.zeros_like(q)
    state = d._state(q, z, z)
    axis, chord, tangent, normal = direct_frame(d, d.y, q)
    row = np.searchsorted(d.y, mesh.points[:, 1])
    target = (
        axis[row]
        + (mesh.points[:, 0:1] - d.beam.axis) * chord[row]
        + mesh.points[:, 2:3] * normal[row]
    )
    np.testing.assert_allclose(mesh.points + state.u, target, atol=4e-14)
    np.testing.assert_allclose(d.axis_z(q), axis[:, 2], atol=4e-14)
    np.testing.assert_allclose(state.u[row == 0], 0.0, atol=1e-15)
    assert axis[-1, 1] < d.y[-1] and axis[-1, 2] < 0
    R = np.stack((chord, tangent, normal), axis=-1)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-14)
    rotation = np.arccos((np.trace(R, axis1=1, axis2=2) - 1) / 2)
    assert d.max_rotation(q) == pytest.approx(rotation.max(), abs=1e-12)
    assert d.min_section_jacobian(q) > 0.9
    assert d.angles(q)[1][-1] == pytest.approx(0.24)
    M, T = d.sections(q)
    assert M[0] == pytest.approx(d.beam.EI * d.curvature[0] @ q[: d.count])
    assert T[0] == pytest.approx(d.beam.GJ * d.twist_rate[0] @ q[d.count :])


def test_virtual_power_and_second_derivative():
    d = RotatingBeam(*setup_beam())
    q = example(d)
    rng = np.random.default_rng(87)
    v, a = rng.normal(size=(2, len(q)))
    state = d._state(q, v, a)
    J = d.jacobian(q)
    force = rng.normal(size=state.u.shape)
    np.testing.assert_allclose(np.einsum("ijk,i->jk", J, v), state.v, atol=3e-14)
    np.testing.assert_allclose(
        d.generalized_load(state, force), np.einsum("ijk,jk->i", J, force), atol=2e-13
    )
    assert v @ d.generalized_load(state, force) == pytest.approx(np.sum(state.v * force), rel=1e-12)
    h = 1e-6
    before = d._state(q - h * v + 0.5 * h * h * a, v - h * a, a)
    after = d._state(q + h * v + 0.5 * h * h * a, v + h * a, a)
    np.testing.assert_allclose((after.u - before.u) / (2 * h), state.v, atol=2e-10)
    np.testing.assert_allclose((after.v - before.v) / (2 * h), state.a, atol=3e-10)


def test_variational_inertia_and_material_acceleration():
    d = RotatingBeam(*setup_beam(count=2))
    q = example(d)
    v = np.array([1.5, -0.6, 0.4, 0.9])
    a = np.array([0.7, 2.5, 0.2, -1.3])
    state = d._state(q, v, a)
    M, g = d.inertia(q, v)
    dry, bias = d.inertia(q, v, dry=True)
    J = d.jacobian(q).reshape(len(q), -1)
    fluid = d.solid.fluid_inertia
    np.testing.assert_allclose(dry - M, J @ (fluid @ J.T), atol=5e-16)
    np.testing.assert_allclose(d.displaced_load(state), J @ (fluid @ state.a.ravel()), atol=2e-15)
    np.testing.assert_allclose((dry - M) @ a + bias - g, d.displaced_load(state), atol=2e-15)
    assert not np.allclose(M, d.M)
    assert linalg.eigvalsh(M)[0] > 0
    h = 1e-6

    # Independently differentiate the kinetic metric in Lagrange's equations.
    def variation(r):
        return (d.inertia(q + h * r, v)[0] - d.inertia(q - h * r, v)[0]) / (2 * h)

    convective = variation(v) @ v - 0.5 * np.array([v @ variation(e) @ v for e in np.eye(len(q))])
    np.testing.assert_allclose(g, convective, atol=4e-10)
    # Independent kinetic energy from velocities on a different quadrature grid.
    x, w = np.polynomial.legendre.leggauss(45)
    y = (x + 1) * d.beam.span / 2
    r0, c0, *_ = direct_frame(d, y, q - h * v)
    r1, c1, *_ = direct_frame(d, y, q + h * v)
    cg = ((r1 - r0) + d.beam.offset * (c1 - c0)) / (2 * h)
    spin = d.beam.radius * (c1 - c0) / (2 * h)
    T = 0.25 * d.beam.span * d.beam.line_mass * w @ (cg**2 + spin**2).sum(axis=1)
    assert 0.5 * v @ dry @ v == pytest.approx(T, rel=1e-9)
    energy = T - 0.5 * state.v.ravel() @ (fluid @ state.v.ravel())
    assert d.energy(state)[0] == pytest.approx(energy, rel=1e-9)


def balanced(d, q, v, f):
    M, g = d.inertia(q, v)
    rhs = np.einsum("ijk,jk->i", d.jacobian(q), f) - g - d.K @ q - d.C @ v
    return d._state(q, v, linalg.solve(M, rhs, assume_a="pos"))


def test_trial_reversible_residual_checked_and_work_split():
    d = RotatingBeam(*setup_beam(damping=0.008))
    rng = np.random.default_rng(54)
    q = example(d)
    f0, f1 = rng.normal(size=(2, *d.solid.points.shape)) * 0.003
    old = balanced(d, q, rng.normal(size=len(q)) * 0.4, f0)
    new = d.trial(old, f1)
    d.trial(old, -f1)
    repeated = d.trial(old, f1)
    np.testing.assert_array_equal(new.u, repeated.u)
    np.testing.assert_array_equal(new.qa, repeated.qa)
    np.testing.assert_allclose(new.q - old.q, 0.5 * d.dt * (new.qv + old.qv), atol=1e-16)
    np.testing.assert_allclose(new.qv - old.qv, 0.5 * d.dt * (new.qa + old.qa), atol=1e-15)
    M, g = d.inertia(new.q, new.qv)
    lhs = M @ new.qa + g + d.K @ new.q + d.C @ new.qv
    np.testing.assert_allclose(lhs, d.generalized_load(new, f1), atol=3e-11)
    work = d.work_diagnostic(old, new, f0, f1)
    gap = sum(work[k] for k in ("work_gap_J", "inertia_gap_J", "residual_work_J"))
    assert work["energy_error_J"] == pytest.approx(gap, abs=1e-16)
    assert abs(work["residual_work_J"]) < 1e-14
    actual = (
        sum(d.energy(new)) - sum(d.energy(old)) + d.dissipation(old, new) - work["nodal_work_J"]
    )
    assert work["energy_error_J"] == pytest.approx(actual, abs=1e-14)


def test_free_motion_energy_and_second_order():
    c, mesh, b, k, damp = setup_beam(count=2, displaced=False)

    def integrate(steps):
        dt = 0.008 / steps
        opt = replace(c, lattice_speed=dt * c.speed_m_s / c.dx)
        d = RotatingBeam(opt, mesh, b, k, damp)
        f = np.zeros_like(mesh.points)
        q = example(d)
        s = balanced(d, q, np.array([1.0, -0.2, 0.7, -0.3]), f)
        E = sum(d.energy(s))
        error = 0.0
        for _ in range(steps):
            s = d.trial(s, f)
            error = max(error, abs(sum(d.energy(s)) / E - 1))
        return s.q, error

    q0, e0 = integrate(128)
    q1, e1 = integrate(256)
    q2, e2 = integrate(512)
    assert np.linalg.norm(q1 - q0) / np.linalg.norm(q2 - q1) > 3.8
    assert e0 > 3.7 * e1 > 3.7**2 * e2
    assert e2 < 1e-5


def test_guarded_load_and_geometry():
    c, mesh, b, k, damp = setup_beam()
    with pytest.raises(ValueError, match="preload"):
        RotatingBeam(c, mesh, replace(b, compression_g=9.81), k, damp)
    with pytest.raises(ValueError, match="endpoint"):
        RotatingBeam(
            replace(c, wall="sharp", displaced_mass=False, outer_time_scheme="impulse"),
            mesh,
            b,
            k,
            damp,
        )
    d = RotatingBeam(c, mesh, b, k, damp)
    z = np.zeros(2 * k)
    q = z.copy()
    q[k - 1] = 20.0
    with pytest.raises(ValueError, match="inverted"):
        d._state(q, z, z)
    with pytest.raises(ValueError, match="finite"):
        d.trial(d.initial(), np.full_like(mesh.points, np.nan))


def test_endpoint_refuses_an_unconverged_force_iteration():
    # Isolate torsion. A very large axial follower-arm derivative gives
    # a fixed-point iteration gain over one, without inverting any section.
    c, mesh, b, k, damp = setup_beam(count=1, displaced=False)
    d = RotatingBeam(c, mesh, replace(b, offset=0.0), k, damp)
    q = np.array([0.0, 0.1])
    old = d._state(q, np.zeros_like(q), np.zeros_like(q))
    f = np.zeros_like(old.u)
    tip = mesh.indices[-1, -1, 0]
    arm = mesh.points[tip, 0] - b.axis
    f[tip, 0] = 8 * d.M[1, 1] / (d.dt**2 * arm)
    with pytest.raises(RuntimeError, match="failed to converge"):
        d.trial(old, f)
    np.testing.assert_array_equal(old.q, q)


def test_highest_supported_shapes_share_reference_motion():
    d = RotatingBeam(*setup_beam(count=6))
    z = np.zeros(12)
    np.testing.assert_allclose(d.jacobian(z), d.phi, atol=2e-13)
    np.testing.assert_allclose(d.inertia(z, z)[0], d.M, atol=2e-14)
