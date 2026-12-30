"""Rigid motions, affine and cylindrical patches, energy and distal free edge."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation

from terra.shell import Plate, PlateStep


def specimen(n=16, nu=0.4):
    return Plate(n, 1, 0.01, 100, 1008, nu)


def test_flat_sheet_pinned_rigid_rotation():
    p = specimen()
    assert_allclose([p.mass.sum(), p.B, p.surface.area.sum()], [1.0, 0.0001, 1.0])
    assert p.surface.count == 16**2
    assert np.all(p.surface.normal[:, 2] > 0)
    for angle in [0.8, 2.1, np.pi]:
        r = Rotation.from_rotvec([0, angle, 0]).as_matrix()
        u = p.points @ (r.T - np.eye(3))
        g = p.geometry(u)
        assert_allclose(u[p.fixed], 0, atol=1e-14)
        assert p.potential(g) < 1.0e-23
        assert np.max(abs(p.gradient(g))) < 1.0e-12
        assert_allclose(np.cross(p.points + u, p.gradient(g)).sum(axis=0), 0, atol=1e-13)


def test_plane_stress_patch():
    p = specimen()
    e = 0.002
    scales = np.sqrt([1 + 2 * e, 1 - 2 * p.nu * e, 1])
    g = p.geometry(p.points * (scales - 1))
    ext, flex = p.parts(g)
    assert flex.sum() < 1e-23
    assert_allclose(ext.sum(), 0.5 * p.E * p.thickness * e**2, rtol=1e-11)
    sigma = p.fields(g)["stress_Pa"]
    assert_allclose(sigma[:, :, 0], p.E * e, rtol=1e-10)
    assert_allclose(sigma[:, :, 1:], 0, atol=1e-10)
    loaded = p.points[:, 0] == p.length
    assert_allclose(p.gradient(g)[loaded, 0].sum(), p.E * e * scales[0] * p.thickness)


def test_cylindrical_bending_without_membrane_locking():
    errors = []
    base_errors = []
    for n in (8, 16, 32, 64, 128):
        p = specimen(n)
        curvature = 1.8
        theta = 2 * np.arcsin(0.5 * p.pitch * curvature) * p.points[:, 0] / p.pitch
        x = p.points.copy()
        x[:, 0] = np.sin(theta) / curvature
        x[:, 2] = (1 - np.cos(theta)) / curvature
        g = p.geometry(x - p.points)
        a, b = p.parts(g)
        assert a.sum() < 1e-23
        assert_allclose(p.fields(g)["bending_J"].sum(), b.sum(), rtol=1e-13)
        reference = p.B * curvature**2 / 2
        correction = p.turn_energy(g).sum()
        assert_allclose(p.fields(g)["turn_correction_J"].sum(), correction, rtol=1e-12)
        # n-1 interior hinges, with exact angles between two circle chords.
        expected = (1 - 1 / n) * ((1 - 0.25 * (curvature / n) ** 2) ** -1 - 1)
        assert_allclose(correction / reference, expected, atol=8e-15)
        errors.append(abs(b.sum() / reference - 1))
        base_errors.append(abs((b.sum() - correction) / reference - 1))
    assert base_errors[2] < 2e-4
    assert base_errors[0] > 4 * base_errors[1] > 16 * base_errors[2]
    assert errors[-2] < 2e-4 and errors[-1] < 5e-5
    assert errors[-3] > 3.5 * errors[-2] > 3.5**2 * errors[-1]


def test_single_hinge_and_unequal_length_reversal():
    p = specimen(10)
    x = np.maximum(p.points[:, 0] - 0.5, 0)

    def kink(theta, stretch=1.0):
        return np.column_stack(
            ((stretch * np.cos(theta) - 1) * x, 0 * x, stretch * np.sin(theta) * x)
        )

    last = -1
    for angle in [15, 60, 90, 130, 170, 178, 179]:
        t = np.deg2rad(angle)
        g = p.geometry(kink(t))
        expected = (2 * p.B / p.pitch) * np.tan(t / 2) ** 2
        assert_allclose(p.parts(g)[1].sum(), expected, rtol=2e-11)
        u = kink(t, 1.001)
        g = p.geometry(u)
        cost = p.parts(g)[1].sum()
        assert cost > last
        last = cost
        # Virtual rotation does not change the stretch of either half.
        eps = 1.0e-5
        a, b = kink(t - eps, 1.001), kink(t + eps, 1.001)
        s, r = p.geometry(a), p.geometry(b)
        delta = p.potential(r) - p.potential(s)
        assert_allclose(np.sum(p.gradient(g) * (b - a)), delta, rtol=2e-6)
        assert_allclose(np.sum(p.gradient(s, r) * (b - a)), delta, rtol=2e-8)
    with pytest.raises(ValueError, match="reversed"):
        p.geometry(kink(np.pi, 1.001))


def test_free_distal_edge_frequency_pinned_strip():
    # With nu=0 a motion independent of span is an unconstrained bending
    # strip, with sin/cosh beam functions and tan(beta L)=tanh(beta L).
    errors = []
    for n in (8, 16, 32):
        p = specimen(n, nu=0.0)
        ids = np.arange(len(p.points)) // (n + 1)
        shape = np.eye(n + 1)[ids, 1:]
        w = np.zeros_like(p.points)
        h = 1.0e-8
        z = p.geometry(w)
        k = np.empty((n, n))
        for i in range(n):
            w[:, 2] = h * shape[:, i]
            # Take a small transverse derivative. At a flat state the
            # membrane term starts at third order in transverse force.
            k[:, i] = shape.T @ ((p.gradient(p.geometry(w))[:, 2] - p.gradient(z)[:, 2]) / h)
        mass = shape.T @ (p.mass[:, None] * shape)
        vals = eigh(k, mass, eigvals_only=True)
        assert abs(vals[0]) < 2.0e-8
        exact = 3.926602312047919**2 * np.sqrt(p.B / p.mass.sum())
        errors.append(abs(np.sqrt(vals[1]) / exact - 1))
    assert errors[-1] < 0.005
    assert errors[-1] < errors[0]


def test_finite_virtual_work_and_force_moment_balance():
    p = specimen(10)
    rng = np.random.default_rng(77)
    a, b, dx = 0.01 * rng.normal(size=(3, *p.points.shape))
    a[:, 2] += 0.15 * p.points[:, 0] ** 2
    A, B = p.geometry(a), p.geometry(b)
    f = p.gradient(A, B)
    assert_allclose((f * (b - a)).sum(), p.potential(B) - p.potential(A), atol=2e-14)
    assert_allclose(f, p.gradient(B, A))
    h = 1.0e-5
    fd = (p.potential(p.geometry(a + h * dx)) - p.potential(p.geometry(a - h * dx))) / (2 * h)
    assert_allclose(fd, (dx * p.gradient(A)).sum(), rtol=2e-9)
    assert_allclose(p.gradient(A).sum(axis=0), 0, atol=1e-14)
    assert_allclose(np.cross(p.points + a, p.gradient(A)).sum(axis=0), 0, atol=1e-14)


def test_implicit_step_with_time_dependent_load():
    p = specimen(8)
    s = PlateStep(p, 0.004)
    state = s.initial()
    work = 0.0
    for i in range(180):
        f = np.zeros_like(p.points)
        f[:, 2] = p.mass * 0.6 * np.sin(i / 19.0)
        new = s.trial(state, f)
        work += 0.5 * ((new.force + state.force) * (new.u - state.u)).sum()
        assert np.max(abs(new.u[p.fixed])) == 0
        state = new
    assert_allclose(work, sum(s.energy(state)), rtol=1e-8)
    with pytest.raises(ValueError, match="pinned"):
        s.initial(v=np.ones_like(p.points))
    with pytest.raises(RuntimeError, match="did not converge"):
        PlateStep(p, 0.004, max_iter=2, rtol=1e-16, atol=1e-16).trial(state, f)
