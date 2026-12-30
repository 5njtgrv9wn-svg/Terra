"""Independent checks for the dimensional cantilever and the finite-wake argument count."""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy import linalg

from terra.cantilever_flutter import (
    _lag_characteristic,
    hermite,
    neutral_mode,
    neutral_scan,
    unstable_count,
)
from tools.molyneux_study import CASE, dry, loring_beam, model, onset, release
from tools.vortex_spectrum import transition


@pytest.fixture
def config():
    return json.loads(CASE.read_text())


@pytest.fixture
def beam(config):
    data = config["input"]
    return model(data, data["mass_axes_over_c"][-1], data["radius_over_c"][-1])


def test_dimensional_station_and_dry_shapes(beam):
    np.testing.assert_allclose(
        [beam.span, beam.chord, beam.axis, beam.offset, beam.line_mass, beam.EI, beam.GJ],
        [1.2192, 0.3048, 0.10668, 0.04572, 1.7857967, 160.83819, 32.16764],
        rtol=1e-6,
    )
    checks = dry(beam, 0.7, 4, cells=80)
    np.testing.assert_allclose(
        [checks["recovered_bending_Nm_per_rad"], checks["recovered_torsion_Nm_per_rad"]],
        [565.3760847, 37.691739],
        rtol=1e-7,
    )
    np.testing.assert_allclose(checks["frequency_Hz"], checks["hermite_frequency_Hz"], rtol=8e-5)
    assert np.min(checks["nodal_mode_assurance"].diagonal()) > 0.99998
    assert np.array_equal(checks["bending_elastic_fractions"] > 0.5, [True, False, True])
    assert np.array_equal(np.sign(checks["tip_twist_rad_per_0p1_ft_down"]), [1, -1, 1])
    assert checks["spar_nodes_over_span"][:2] == [[], []]
    assert 0.8 < checks["spar_nodes_over_span"][2][0] < 0.85


def test_uncoupled_and_offset_limits_and_damping(beam):
    plain = replace(beam, offset=0).strips(2)
    beta = np.array([1.875104068712, 4.694091132974])
    bend = beta**2 * np.sqrt(beam.EI / beam.line_mass) / beam.span**2
    torsion = (
        np.array([0.5, 1.5]) * np.pi * np.sqrt(beam.GJ / beam.line_mass) / (beam.span * beam.radius)
    )
    actual = np.sqrt(linalg.eigvalsh(plain.K, plain.dry_M))
    np.testing.assert_allclose(actual, np.sort(np.r_[bend, torsion]), rtol=2e-11)
    coupled = beam.strips(2, damping=0.006)
    assert coupled.dry_M[0, 2] > 0
    np.testing.assert_allclose(
        coupled.dry_M[2:, 2:],
        plain.dry_M[2:, 2:] * (1 + (beam.offset / beam.radius) ** 2),
        atol=1e-14,
    )
    vals, vecs = linalg.eigh(coupled.K, coupled.dry_M)
    np.testing.assert_allclose(
        vecs.T @ coupled.C @ vecs, np.diag(0.012 * np.sqrt(vals)), atol=1e-12
    )
    reverse = replace(beam, offset=-beam.offset).strips(2)
    assert reverse.dry_M[0, 2] < 0
    np.testing.assert_allclose(linalg.eigvalsh(reverse.K, reverse.dry_M), vals)


def test_axial_geometric_stiffness(beam):
    loaded = replace(beam, compression_g=9.80665)
    solid = loaded.strips(count=5)
    mass, stiff = hermite(loaded, 80)
    freq = np.sqrt(linalg.eigvalsh(solid.K, solid.dry_M)[:3])
    np.testing.assert_allclose(freq, np.sqrt(linalg.eigvalsh(stiff, mass)[:3]), rtol=7e-5)
    base = beam.strips(5)
    assert freq[0] < np.sqrt(linalg.eigvalsh(base.K, base.dry_M)[0])
    with pytest.raises(ValueError):
        replace(beam, compression_g=1e5).strips()


@pytest.mark.parametrize("mirror,damping", [(False, 0.0), (True, 0.01)])
def test_lag_polynomial_and_entire_unstable_count(beam, mirror, damping):
    w = beam.wing(m=3, n=5, wake_chords=3, count=2, mirror=mirror, damping=damping)
    # Compare determinant polynomials at complex points, static conditions
    # and the apparent pole of the Newmark derivative at lag=-1.
    step = transition(w, 29.0)
    lag = np.array([0, 0.5, 0.4 + 0.3j, -1, 1, 1.02, np.exp(0.006j)])
    wake = np.einsum("ijk,bj->bik", w._W, lag[:, None] ** w._lag)
    phase, mag = _lag_characteristic(w, 29.0, lag, wake)
    exact = np.array([linalg.det(np.eye(len(step)) - z * step) for z in lag])
    np.testing.assert_allclose(phase / phase[0] * np.exp(mag - mag[0]), exact, rtol=2e-10)
    speeds = [16.0, 32.0, 1.15 * w.divergence()]
    roots = unstable_count(w, speeds, samples=2048)
    direct = [np.sum(abs(linalg.eigvals(transition(w, u))) > 1 + 1e-10) for u in speeds]
    assert [r["unstable_multipliers"] for r in roots] == direct
    assert direct[0] == 0 and direct[1] == 2 and direct[2] % 2 == 1


def test_sweep_and_release_do_not_use_target_data(beam, config):
    c = config["controls"]
    wing = beam.wing(**c["direct"])
    p = onset(wing, c)[0]
    assert p.speed_m_s == pytest.approx(27.31591933, rel=1e-5)
    assert p.residual < 1e-10
    mode = neutral_mode(wing, p)
    assert mode["scaled_singular_min"] < 1e-10
    assert np.sum(mode["dry_kinetic_fractions"]) == pytest.approx(1.0)
    assert 0.15 < mode["bending_elastic_fraction"] < 0.35
    for ratio in [0.95, 1.0, 1.05]:
        out = release(wing, p, c, ratio)
        fit = out["fits"][0]
        for channel in ("tip", "pitch"):
            assert not fit[channel]["at_bound"]
            assert fit[channel]["growth_per_s"] == pytest.approx(out["growth_per_s"], abs=0.08)
        assert (
            max(
                out[k]
                for k in (
                    "relative_energy_residual",
                    "relative_balance",
                    "relative_panel_force_error",
                    "relative_panel_lift_error",
                )
            )
            < 1e-9
        )
        if ratio != 1:
            assert (ratio - 1) * out["growth_per_s"] > 0
            assert (ratio - 1) * out["work_J"] > 0


def test_guards(beam):
    for changes in (dict(offset=beam.chord), dict(radius=0), dict(EI=-1), dict(axis=np.nan)):
        with pytest.raises(ValueError):
            replace(beam, **changes)
    w = beam.wing(m=3, n=6, wake_chords=8, count=2)
    for k in ([0, 1], [0.1, 0.2, 0.2], [0.2, 6.0]):
        with pytest.raises(ValueError):
            neutral_scan(w, k)
    with pytest.raises(ValueError):
        unstable_count(w, [24.0], samples=32)
    with pytest.raises(ValueError):
        unstable_count(w, [24.0], samples=2**26)
    with pytest.raises(ValueError, match="damping"):
        neutral_scan(beam.wing(m=3, n=6, wake_chords=8, count=2, damping=0.01), [0.1, 0.5])


def test_loring_inertia_and_second_bending(config):
    inputs = config["loring_companion"]["input"]
    b = loring_beam(inputs)
    # Independent rounded values from Berci and Torrigiani, section 5.
    assert round(b.line_mass * b.radius**2, 4) == 0.0471
    with pytest.raises(ValueError):
        loring_beam(dict(inputs, axis_radius_over_c=0.10))
    vals = dry(b, 1.0, 4, modes=4)
    np.testing.assert_allclose(vals["frequency_Hz"], [1.2122, 7.5708, 17.8862, 21.1282], atol=1e-4)
    np.testing.assert_allclose(vals["frequency_Hz"], vals["hermite_frequency_Hz"], rtol=2e-4)
    assert np.array_equal(vals["bending_elastic_fractions"] > 0.5, [True, True, False, True])
    controls = config["controls"]

    def speed(count):
        wing = b.wing(
            **controls["direct"], count=count, rho=inputs["air_kg_per_m3"], mirror=inputs["mirror"]
        )
        return onset(wing, controls)[0].speed_m_s

    full = speed(4)
    assert speed(1) > 1.1 * full
    assert speed(2) == pytest.approx(full, rel=0.005)
