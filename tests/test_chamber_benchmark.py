"""Radial-wave, virtual-work and fully coupled sealed-volume checks."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import root
from scipy.special import spherical_jn

from terra import enclosed
from tools.chamber_benchmark import Chamber, Membrane, Waves, convergence, simulate, sphere


def _radial_quadrature():
    r, w = np.polynomial.legendre.leggauss(120)
    r = (r + 1) / 2
    return r, w * r**2 / 2


def test_modal_mass_wall_spring_and_radial_viscosity_by_direct_integration():
    c = Chamber()
    waves = Waves(c, c.dt(8), 2, 12)
    x = waves.x[:, None]
    r, weight = _radial_quadrature()
    f = spherical_jn(1, x * r) / spherical_jn(1, x)
    df = x * spherical_jn(1, x * r, derivative=True) / spherical_jn(1, x)
    div = df + 2 * f / r

    def inner(q):
        return (q * weight) @ q.T

    # The moving boundary contributes one generalized coordinate.
    m = c.ratio + inner(f)
    k = c.stiffness + inner(div)
    d = 2 * c.viscous * (inner(df) + 2 * inner(f / r))
    assert_allclose(m, np.diag(waves.b), rtol=1e-10, atol=2e-9)
    assert_allclose(k, np.diag(waves.b * waves.x**2), rtol=1e-10, atol=2e-7)
    assert_allclose(d, waves.damping, rtol=1e-10, atol=2e-9)
    assert np.linalg.eigvalsh(d)[0] > 0


def test_undamped_limit_mean_pressure_and_kinetic_energy():
    c = replace(Chamber(), nu_m2_s=0.0)
    wave = Waves(c, c.dt(8), 100, 12)
    r, w = _radial_quadrature()
    p, u = wave.profile(r)
    p_even, u_even = wave.profile(r, stride=2)
    assert_allclose(p_even, p[::2], atol=1e-14)
    assert_allclose(u_even, u[::2], atol=1e-14)
    assert_allclose(3 * p @ w, wave.mean, atol=2e-13)
    assert_allclose(3 * p**2 @ w, wave.compression, atol=2e-13)
    assert_allclose(3 * u**2 @ w, wave.kinetic, atol=2e-13)
    assert_allclose(wave.profile([1])[1][:, 0], wave.speed, atol=2e-13)
    assert_allclose(wave.energy, 1, atol=1e-12, rtol=0)
    assert_allclose(wave.traction[0], 1)


def test_static_limit_and_strain_rate_dissipation():
    c = Chamber()
    waves = Waves(c, c.period / 800, 800, 12)
    rate = 6 * np.sum((waves.v @ waves.damping) * waves.v, axis=1)
    dt = c.period * c.sound_m_s / (800 * c.radius_m)
    lost = dt * ((rate[:-1] + rate[1:]) / 2).sum()
    assert_allclose(lost, 1 - waves.energy[-1], atol=1e-7)
    assert lost > 0
    static = np.sum(1 / (waves.x**2 * waves.b))
    assert_allclose(static, 1 / (3 + c.stiffness), atol=5e-6)


def test_modal_refinement_for_the_four_period_window():
    check = convergence(Chamber(), 16)
    assert check["wall"] < 1e-6
    assert check["traction"] < 1e-6
    assert check["trace"] < 0.003
    assert check["pressure"] < 0.0005
    assert check["velocity"] < 1e-6
    assert check["energy_fraction_max"] < 1e-6
    assert 0.07 < check["final_loss_fraction"] < 0.09


def test_viscous_continuum_pole_from_direct_boundary_condition():
    c = Chamber()

    # For an exponential in scaled time, solve the radial PDE directly.
    # The complex wave number and the surface shear term both depend on s.
    def boundary(z):
        s = complex(*z)
        b = 1 + 2 * c.viscous * s
        x = -1j * s / np.sqrt(b)
        fluid = b * x * spherical_jn(0, x) / spherical_jn(1, x) - 4 * c.viscous * s
        residual = c.ratio * s**2 + c.stiffness + fluid
        return [residual.real, residual.imag]

    pole = root(boundary, [-0.01, 2])
    assert pole.success and pole.x[0] < 0
    s = complex(*pole.x)
    waves = Waves(c, c.dt(8), 2, 32)
    matrix = np.diag(waves.b * (s**2 + waves.x**2)) + s * waves.damping
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    assert singular_values[-1] < 5e-8


@pytest.mark.parametrize("n", [6, 8])
def test_constant_pressure_virtual_work_and_discrete_membrane_motion(n):
    c = Chamber()
    wall = sphere(c, n)
    dt = c.dt(n)
    membrane = Membrane(c, wall, dt)
    dyn = membrane.dynamics
    load = wall.distribute(enclosed.reactions(wall, c.initial_Pa))
    assert_allclose(load.sum(axis=0), 0, atol=1e-16)
    assert_allclose(membrane.force(load), c.initial_Pa * c.area)
    phase = 2 * np.arctan(0.5 * dt * np.sqrt(c.spring / c.mass))
    state = dyn.initial(force=load)
    assert_allclose(membrane.position(state.a), c.initial_Pa * c.area / c.mass)
    for i in range(1, 80):
        state = dyn.trial(state, load)
        analytical = c.initial_Pa * c.area / c.spring * (1 - np.cos(phase * i))
        assert_allclose(membrane.position(state.u), analytical, atol=1e-17, rtol=0)
        assert_allclose(sum(dyn.energy(state)), c.initial_Pa * c.area * analytical, atol=1e-18)


@pytest.mark.astra
def test_production_sealed_impulse_coupling():
    # A short coarse run tests signs, force timing and the energy identity.
    # The stricter four-grid accuracy study is recorded alongside the guide.
    c = Chamber()
    row = simulate(c, 6, scheme="impulse")
    assert row["complete_window"] and row["chamber"]["time_scheme"] == "impulse"
    assert row["mean_iterations"] >= 2 and row["max"]["ratio"] <= 1
    assert all(row["criteria"][k] for k in ("work", "mass", "impulse", "frequency"))
    assert row["max"]["geometry_gap_m3"] < 1e-11 * c.volume
    assert row["max"]["lattice_work_gap_J"] < 1e-10 * c.initial_energy
    assert_allclose(row["centered_work_J"], row["lattice_work_J"], atol=1e-8 * c.initial_energy)
    assert row["endpoint_rms_relative"]["radius_change_m"] < 0.12
    assert 0 < row["measured_loss_fraction"] < 0.3
    assert set(row["profiles"]) == {"pressure_Pa", "radial_velocity_m_s"}
