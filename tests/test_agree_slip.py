"""Experimental free-slip control. Only run the short H tests by explicit opt-in."""

import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tools import agree_data as ag
from tools import agree_gauge as gauge
from tools import agree_orbit as driver
from tools import agree_slip as slip
from tools import agree_slip_report as audit


@pytest.mark.parametrize("n", [40, 80])
def test_wall_locations_and_unchanged_command(n):
    c = driver.Case("orbit", n, "tunnel")
    opt = slip.options(c)
    prior = c.options()
    x, y, z = opt["origin"]
    nx, ny, nz = opt["shape"]
    zplus = z + (nz - 1) * c.h
    np.testing.assert_allclose([z + 1.5 * c.h, zplus - 1.5 * c.h], [-0.9, 0.9], rtol=0, atol=1e-15)
    assert prior["shape"] == (nx, ny, 2 * (nz - 4))
    assert prior["origin"][:2] == (x, y)
    assert opt == dict(prior, origin=opt["origin"], shape=opt["shape"])
    with pytest.raises(ValueError):
        slip.options(replace(c, registration=0.5))


def test_streaming_after_specular_reflection_preserves_tangential_momentum():
    rng = np.random.default_rng(7)
    state = rng.uniform(0.001, 0.03, (20, 11, 1, 19))
    old = state[..., 2:-2].copy()
    slip.reflect(state)
    np.testing.assert_array_equal(state[..., 2:-2], old)
    actual = np.stack([np.roll(a, d, axis=(0, 1, 2)) for a, d in zip(state, slip.D)])
    mass_change = (actual[:, 1:-1, :, 2:-2] - old[:19, 1:-1]).sum()
    assert mass_change == pytest.approx(slip.net_flux(state), abs=2e-14)
    initial = old[:19].sum((1, 2, 3))
    after = actual[..., 2:-2].sum((1, 2, 3))
    assert after.sum() == pytest.approx(initial.sum(), abs=2e-14)
    np.testing.assert_allclose((after - initial) @ slip.D[:, :2], 0, atol=2e-14)
    # Momentum exchange on the fluid is twice reflected normal momentum.
    expected = 2 * (
        old[:19][slip.D[:, 2] < 0, ..., 0].sum() - old[:19][slip.D[:, 2] > 0, ..., -1].sum()
    )
    assert (after - initial) @ slip.D[:, 2] == pytest.approx(expected, abs=2e-14)
    np.testing.assert_array_equal(state[19, ..., :2], old[19, ..., 1::-1])
    np.testing.assert_array_equal(slip.D[slip.FLIP[:19]], slip.D * [1, 1, -1])


@pytest.fixture(scope="module")
def native():
    digest = os.getenv("AGREE_SLIP_LIBRARY_SHA256")
    if not digest:
        pytest.skip("optional pinned ASTRA H controls, see docs/agree-slip.md")
    import astra_les

    slip.guarded(astra_les, digest)
    with pytest.raises(ValueError, match="exact pinned"):
        slip.guarded(astra_les, "changed")
    return astra_les, digest


@pytest.mark.parametrize("boundary", ["periodic", "radiation"])
def test_reflected_wave_and_outlet_corner_stencil(native, boundary):
    """A nontrivial tangential and normal velocity wave touches both walls."""
    astra, digest = native
    nx, nz = 21, 16
    opts = dict(
        dx=1.0,
        dt=0.05,
        rho=1.2,
        nu=0.05,
        velocity=(0.7, 0.0, 0.0),
        boundary=boundary,
        collision="recursive",
        threads=1,
    )
    x, z = np.meshgrid(
        2 * np.pi * np.arange(nx) / nx, np.pi * (np.arange(nz) + 0.5) / nz, indexing="ij"
    )
    density = (1.2 + 0.002 * np.cos(x + 1.1) * np.cos(z))[:, None]
    velocity = np.stack(
        [0.7 + 0.03 * np.sin(x) * np.cos(2 * z), 0.01 * np.cos(z), 0.05 * np.cos(x) * np.sin(z)],
        axis=-1,
    )[:, None]
    with (
        astra.Flow((nx, 1, nz + 4), **opts) as half,
        astra.Flow((nx, 1, 2 * nz), **opts) as pair,
    ):
        pair.initialize(
            np.concatenate([velocity, velocity[:, :, ::-1] * [1, 1, -1]], axis=2),
            np.concatenate([density, density[:, :, ::-1]], axis=2),
        )
        half.initialize(
            np.pad(velocity, ((0, 0), (0, 0), (2, 2), (0, 0)), mode="edge"),
            np.pad(density, ((0, 0), (0, 0), (2, 2)), mode="edge"),
        )
        bc = slip.Tunnel(half, astra, digest)
        bc.update(verify=True)
        half.trial()
        with pytest.raises(RuntimeError, match="accepted"):
            bc.update()
        half.rollback()
        for _ in range(64):
            pair.trial()
            pair.commit()
            half.trial()
            half.commit()
            bc.update(verify=True)
            p, h = pair.fields(), half.fields()
            for key in ("density", "velocity", "nu_sgs"):
                np.testing.assert_allclose(
                    p[key][:, :, :nz], h[key][:, :, 2:-2], atol=2e-11, rtol=0
                )
            if boundary == "periodic":
                assert h["density"][:, :, 2:-2].sum() == pytest.approx(density.sum(), abs=5e-11)


def test_frame_limit_and_discrete_chord_counts():
    # Number of integer horizontal (vertical) lines times the length of
    # the intersection for an axis-aligned rectangle.
    xz = np.array([[0.2, 0.4], [4.9, 0.4], [4.9, 2.3], [0.2, 2.3]])
    measure, number = gauge.widths(xz, np.zeros(3), 1.0)
    np.testing.assert_allclose(measure[:2], [4.7 * 2, 1.9 * 4])
    frame = np.array([0.02, -0.04])
    assert abs(gauge.gauge_moment(np.full(4, 10.0), frame)) < 1e-17
    assert gauge.gauge_moment(measure, np.array([0.0, frame[1]])) == pytest.approx(
        (measure[2] - measure[3]) * frame[1] ** 2 / 6, abs=1e-16
    )
    assert number > 0
    with pytest.raises(ValueError, match="cut links"):
        gauge.shift(driver.Case("orbit", 40, "tunnel"), xz, np.tile(frame, (4, 1)), np.zeros(3), 0)


def test_mirror_onset_does_not_change_scoring_window_or_gas_balance():
    c = driver.Case("orbit", 40, "tunnel")
    phase = 2 * np.pi * (np.arange(1, c.steps + 1) - c.steps) / c.period
    angle = 0.24 + 0.05 * np.sin(phase)
    rate = 0.05 * ag.OMEGA * np.cos(phase)
    cm = 0.1 * np.cos(phase)
    h = {k: np.zeros(c.steps) for k in driver.HISTORY}
    h.update(
        angle_rad=angle,
        rate_rad_s=rate,
        CM_ea=cm,
        CM_quarter=cm,
        links=np.ones(c.steps),
        work_J=ag.TORQUE * rate * cm * c.dt,
    )
    k = np.unique(np.r_[np.arange(0, c.steps, 10 * c.n), c.steps])
    fields = {name: np.zeros(len(k)) for name in slip.CHECKS}
    nx, _, nz = slip.options(c)["shape"]
    area = 0.1
    volume = area * ag.CHORD**2 * c.h
    fields.update(
        step=k,
        gas_kg=np.full(len(k), ag.RHO * ((nx - 2) * (nz - 4) * c.h**3 - volume)),
        volume_m3=np.full(len(k), volume),
    )
    assert audit.metrics(c, area, h, fields)["pass_numerics"]
    h["mirror_dCM"][: c.hold] = 0.3
    paired = audit.mirror(c, h, fields)
    assert paired["checks"]["passes_tunnel_check"]
    assert sum(w["scored"] for w in paired["windows"]) == 6
    assert paired["primary_mean_J"] == paired["reflected_mean_J"]
    h["mirror_dCM"][:] = 2 * cm
    split = audit.mirror(c, h, fields)
    assert not split["checks"]["passes_tunnel_check"]
    assert split["reflected_mean_J"] == 0
    assert split["primary_mean_J"] == pytest.approx(2 * ag.TORQUE * np.pi * 0.05 * 0.1, rel=1e-6)
    ref = SimpleNamespace(angle=angle[-c.period :], cm=cm[-c.period :])
    mismatch = audit.compare(c, ref, h, h, False)
    assert mismatch["agrees_with_mirror"] is None
    result = audit.compare(c, ref, h, h, True)
    assert result["agrees_with_mirror"]
    assert result["quadrature_Nm_per_rad"] == pytest.approx(2 * ag.TORQUE)
    fields["gas_kg"][-1] += 0.0001
    with pytest.raises(ValueError, match="mass balance"):
        audit.metrics(c, area, h, fields)
    fields["mass_defect_kg"] = fields["gas_kg"] - fields["gas_kg"][0]
    assert not audit.metrics(c, area, h, fields)["pass_numerics"]


@pytest.mark.parametrize(("amplitude", "pitch"), [(0.0, 0.0), (0.35, 0.0), (0.20, 0.003)])
def test_half_foil_against_two_body_motion(native, amplitude, pitch):
    """Includes cut motion, occupancy changes and an independently applied heave."""
    astra, digest = native
    ref = ag.reference()
    c = driver.Case("orbit", 40, "tunnel", pilot=True)
    full, short = [
        driver.Section(replace(c, domain=kind), ref.vertices) for kind in ("tunnel", "wide")
    ]
    angle = 0.25
    steps = 96
    omega = 2 * np.pi / (c.dt * steps)
    count = 2 * len(ref.vertices)

    def points(j):
        rise = amplitude * c.h * np.sin(omega * j * c.dt)
        speed = amplitude * c.h * omega * np.cos(omega * j * c.dt)
        rate = pitch * omega * np.cos(omega * j * c.dt)
        p, v = full.state(angle + pitch * np.sin(omega * j * c.dt), rate)
        p[:count, 2] += rise
        p[count:, 2] -= rise
        v[:count, 2] += speed
        v[count:, 2] -= speed
        return p, v

    def short_domain(opts):
        # Keep both parallel walls at their actual locations. Shorten
        # the axial domain for this unit test of the reflection only.
        return dict(opts, shape=(81, *opts["shape"][1:]), origin=(-0.5, *opts["origin"][1:]))

    with (
        astra.Flow(**short_domain(slip.options(c))) as half,
        astra.Flow(**short_domain(c.options())) as pair,
    ):
        p, _ = points(0)
        half.set_surface(p[:count], short.faces, periodic_y=True)
        pair.set_surface(p, full.faces, periodic_y=True)
        bc = slip.Tunnel(half, astra, digest)
        bc.update(verify=True)
        initial = bc.sample(c, half.diagnostics())
        changes = 0
        for j in range(1, steps + 1):
            p, v = points(j)
            left = pair.trial_surface(p, v)
            pair.commit()
            right = half.trial_surface(p[:count], v[:count])
            half.commit()
            before = half.diagnostics()
            bc.update(verify=True)
            after = half.diagnostics()
            changes += after["covered_sites"] + after["uncovered_sites"]
            # The equilibrium subtracted by ASTRA uses area-mean wall
            # velocity over *all* bodies. Opposite heaves cancel this
            # velocity in the doubled domain. Check the net force, the
            # moment split and the actual power separately.
            diff = right - left[:count]
            if not amplitude:
                np.testing.assert_allclose(diff, 0, rtol=0, atol=5e-10)
            np.testing.assert_allclose(diff.sum(axis=0), 0, rtol=0, atol=5e-10)
            n = count // 2
            predicted = gauge.shift(c, p[:n, ::2], v[:n, ::2], half.origin, after["links"])
            assert driver.torque(p[:count], diff) == pytest.approx(predicted, abs=1e-10)
            assert before == after
            expected = np.sum(right * v[:count]) * c.dt
            assert after["ib_body_work"] == pytest.approx(expected, rel=1e-11, abs=1e-14)
            rate = pitch * omega * np.cos(omega * j * c.dt)
            pair_expected = 2 * (expected - c.dt * rate * predicted)
            assert pair.diagnostics()["ib_body_work"] == pytest.approx(pair_expected, abs=5e-12)
            if j % 12 == 0:
                sample = bc.sample(c, after)
                assert sample[3] < 1e-14
                assert abs(sample[-2]) / initial[5] < 1e-11
                assert sample[-1] == pytest.approx(
                    ref.shape["area_c2"] * ag.CHORD**2 * c.h, rel=1e-11
                )
        assert (changes > 0) == bool(amplitude)
