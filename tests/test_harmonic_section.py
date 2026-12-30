"""Independent sign, inertia and work checks for the prescribed section."""

import numpy as np
import pytest

from terra.flutter import Strips
from terra.mount import RigidVolume
from tools import harmonic_followup as hf
from tools import harmonic_orbits as ho
from tools import harmonic_replay as hr
from tools import harmonic_section as hs
from tools import harmonic_transfer as ht
from tools.grid_phase import CHORD, PIVOT, occupied_sites, section


def test_matrix_and_clock():
    tests = hs.matrix()
    assert len(tests) == 33 and len(hs.matrix(True)) == 4
    for t in tests.values():
        s = section(t.config()["section"])
        assert s.flow_options["shape"] == (6 * t.n + 1, 1, 3 * t.n)
        assert t.steps == t.hold + 6 * t.period
        assert t.hold * s.dt * t.speed / CHORD == pytest.approx(12)
        target = 15 if t.speed == 6 else 14
        assert 1 / (t.period * s.dt) == pytest.approx(target, rel=0.0001)
        assert s.offset_dx == -t.offset
        assert s.wall == ("sharp" if t.method == "sharp" else "diffuse")
        assert s.marker_kernel == ("bao5" if t.method == "bao5" else "roma")


def test_held_rise_and_coherent_orbit():
    t = hs.matrix()["base9-sharp-both"]
    s = section(t.config()["section"])
    q, v, a = hs.trajectory(t, s.dt)
    for data in (q, v, a):
        assert np.max(abs(data[: t.hold + 1])) == 0
    end = t.hold + t.period
    w = 2 * np.pi / (t.period * s.dt)
    np.testing.assert_allclose(q[end], [0.5 * t.amplitude, 0.0], atol=1e-15)
    np.testing.assert_allclose(v[end], [0.0, w * t.amplitude], atol=1e-15)
    np.testing.assert_allclose(a[end], -(w**2) * q[end], atol=1e-14)
    np.testing.assert_allclose(np.gradient(q, s.dt, axis=0)[1:-1], v[1:-1], atol=6e-8)
    np.testing.assert_allclose(ht.project(q[-t.period :], t.period, t.amplitude)[0], ht.MIX)


def test_exact_rigid_inertia_and_power():
    s = section(hs.matrix()["base9-roma-both"].config()["section"])
    mesh = s.structural_geometry
    q, v, a = np.array([0.01, 0.21]), np.array([1.4, -7.3]), np.array([-15.0, 80.0])
    pos, vel = hs.kinematics(mesh.points, q, v)
    x = pos[:, 0] - hs.AXIS
    z = pos[:, 2] + hs.B * q[0]
    accel = np.column_stack(
        [a[1] * z - v[1] ** 2 * x, np.zeros_like(x), -hs.B * a[0] - a[1] * x - v[1] ** 2 * z]
    )
    inertia = RigidVolume(mesh, s.rho_kg_m3).fluid_inertia
    forces = (inertia @ accel.ravel()).reshape(-1, 3)
    lift, moment = hs.resultant(pos, forces, q[0])
    target = hs.inertia_load(hs.interior(mesh, s.rho_kg_m3), q[None], v[None], a[None])
    np.testing.assert_allclose(target[0], [lift, moment], atol=1e-16)
    assert np.sum(forces * vel) == pytest.approx(-hs.B * lift * v[0] + moment * v[1])


@pytest.mark.parametrize("k", [0.0, 0.39, 0.628, 1.5])
def test_direct_thin_plate_formula_agrees_with_separate_galerkin_model(k):
    speed, rho, span, b = 6.0, 1.2, 0.16, hs.B
    strip = Strips(
        b=b,
        a=2 * PIVOT - 1,
        rho=rho,
        M=np.eye(2),
        K=2 * np.eye(2),
        H=[[1, 0]],
        P=[[0, 1]],
        weights=[span],
    )
    omega = k * speed / b
    full = strip.dynamic_stiffness(speed, omega)
    load = strip.K - omega**2 * strip.dry_M - full
    norm = 0.5 * rho * speed**2 * span * CHORD**2
    np.testing.assert_allclose(ht.GENERALIZED @ ht.thin_plate(k), load / norm, atol=1e-11)
    if k == 0:
        np.testing.assert_allclose(
            ht.thin_plate(0), [[0, 2 * np.pi], [0, (PIVOT - 0.25) * 2 * np.pi]]
        )


def test_complex_projection_and_signed_work():
    n, amplitude = 201, 0.04
    matrix = np.array([[1 + 3j, 2 + 0.5j], [-1 + 0.1j, 0.4 - 0.2j]])
    z = matrix @ ht.MIX
    phase = np.arange(1, 3 * n + 1)[:, None] * (2 * np.pi / n)
    y = amplitude * np.imag(np.exp(1j * phase) * z)
    measured = ht.project(y + 0.2 + 0.01 * np.cos(3 * phase), n, amplitude)
    np.testing.assert_allclose(measured, np.tile(z, (3, 1)))
    v = amplitude * np.real(np.exp(1j * phase) * ht.MIX)
    w = 2 * np.mean(np.sum((y @ ht.GENERALIZED) * v, axis=1)) / amplitude**2
    transfer = ht.transfer(matrix)
    assert w == pytest.approx(transfer["mixed"])
    assert transfer["pitch"] == pytest.approx(-0.2)
    assert transfer["heave"] == pytest.approx(-1.5)
    assert transfer["cross"] == pytest.approx(0.25 * 2 - 0.5)
    with pytest.raises(ValueError, match="complete cycles"):
        ht.project(y[1:], n, amplitude)


def test_static_translation_gain_and_threshold_bracket():
    t = hs.matrix()["base9-roma-heave"]
    pairs = [dict(d=d, CL=2 * d, CM_ea=-d) for d in (0.005, 0.015, 0.030)]
    law = ht.static_curve(pairs, [], t)
    np.testing.assert_allclose(law["harmonic_gain"], [-24.0, 12.0], atol=1e-14)
    assert law["mixed_work"] == pytest.approx(6)
    jump = [dict(d=d, CL=float(d > 0.005), CM_ea=0.0) for d in (0.0049, 0.0051, 0.03)]
    law = ht.static_curve(jump, [dict(d=0.005)], t)
    assert law["bracket_gains"][0][0] < law["harmonic_gain"][0] < law["bracket_gains"][1][0]
    with pytest.raises(ValueError, match="insufficient"):
        ht.static_curve(pairs[:1], [], t)


def test_independent_cycle_range():
    # The extremes require pairing a heave period with a different pitch period.
    h = np.array([[0, -100], [0, 0], [0, 1], [0, 2]])
    p = np.array([[0, -100j], [0, 1j], [0, 0.5j], [0, 0j]])
    assert ht.mixed_range(h, p) == [0, 2]


def test_sharp_occupancy_and_switches_across_chunk_boundary():
    test = hs.matrix()["large9-sharp-heave"]
    mesh = section(test.config()["section"]).structural_geometry
    q = np.zeros((515, 2))
    q[512:, 0] = [test.amplitude, -test.amplitude, 0.0]
    sites, switches = ht.occupancy(mesh, test, q)
    baseline = occupied_sites(test.n, 0.0)
    assert np.all(sites[:512] == baseline)
    # The two translated positions have equal counts but different masks.
    assert sites[-3:].tolist() == [baseline - 1, baseline - 1, baseline]
    assert switches[-3:].tolist() == [1, 2, 1]


def test_free_orbit_regression_on_a_nonintegral_number_of_cycles():
    t = np.linspace(0.24, 0.4, 1001)[1:]
    f = 14.0012
    expected = np.array([0.00015j, 0.002, 0.0004 - 0.0002j, 0.00017 + 0.00001j])
    motion = np.imag(np.exp(2j * np.pi * f * t[:, None]) * expected)
    signals = motion + 0.002 + t[:, None] * 0.01 + 0.0005 * np.cos(2 * np.pi * 6.4 * t[:, None])
    actual, report = ho.fit(t, signals, f, 6.4)
    np.testing.assert_allclose(actual, expected, atol=1e-16)
    assert max(report["residual_fraction"]) < 1e-12
    _, no_low = ho.fit(t, signals, f, None)
    assert min(no_low["residual_fraction"]) > 0.01
    with pytest.raises(ValueError, match="degenerate"):
        ho.fit(t, signals, f, f)
    with pytest.raises(ValueError, match="invalid"):
        ho.fit(t[::-1], signals, f, 6.4)


def test_frozen_orbit_work_normalization_and_sign():
    # The translation-only moment is real and therefore contributes Im(H/theta) M_H.
    matrix = np.array([[1.4j, 0.7j + 2], [0.8 + 0.1j, 0.4 - 0.2j]])
    z = np.r_[ht.MIX, matrix @ ht.MIX]
    gain = ht.transfer(matrix)
    controls = {
        key: dict(
            measured=gain,
            previous=gain,
            theory=gain,
            translation_only=dict(harmonic_gain=[0.0, matrix[1, 0].real]),
        )
        for key in hs.METHODS
    }
    for amplitude in (1, -0.004j, 0.0005 * np.exp(1j * 0.3)):
        result = ho.projection(z * amplitude, controls)
        assert result["measured_wing_support_work"] == pytest.approx(gain["mixed"])
        assert result["projected_work"]["sharp"] == pytest.approx(gain["mixed"])
        assert result["static_translation_work"]["sharp"] == pytest.approx(0.4)
        assert result["roma_minus_sharp"]["full"] == 0


def test_complex_orbit_work_terms():
    r = 0.42 - 0.34j
    t = np.array([[2 - 3j, 1 + 2j], [-3 - 0.1j, 0.4 + 0.25j]])
    u = np.array([r, 1])
    terms = ho.decompose(t, r)
    assert terms["cross_in_phase"] == pytest.approx(-0.34 * (0.5 - 3.0))
    assert terms["cross_quadrature"] == pytest.approx(0.42 * (-1.0 - 0.1))
    assert sum(terms.values()) == pytest.approx(ht.work(t @ u, u))


def test_followup_and_measured_carriers():
    test = hf.experiment()
    assert test.motion == "both" and test.amplitude == 4 * hs.BASE and test.method == "sharp"
    signals = dict(
        frequency_Hz=45000 / 3214,
        heave_per_pitch=dict(real=-0.3, imag=0.4),
        amplitude=[0.002, 0.004],
    )
    source = dict(
        records=[
            dict(n=24, speed=9, wall=m, fit=signals, history_prefix_sha256="example")
            for m in ["diffuse", "sharp"]
        ]
    )
    tests = hr.replays(source)
    assert len(tests) == 6
    t, _ = tests["wing-sharp-section-bao5"]
    with hr.carrier(t):
        q, _, _ = hs.trajectory(t, 1 / 45000)
        measured = ht.project(q[-t.period :], t.period, t.amplitude)
        np.testing.assert_allclose(measured, [[-0.3 + 0.4j, 1.0]], atol=1e-13)
        with pytest.raises(ValueError, match="registered"), hr.carrier(t):
            pass
    assert t.motion not in hs.MOTIONS


def test_geometry_only_amplitude_threshold():
    # A pure heave trajectory crosses when its displacement reaches the
    # independently known 0.01143253-cell threshold. Time is discretized.
    t = hs.matrix()["large9-sharp-heave"]
    mesh = section(t.config()["section"]).structural_geometry
    q = np.array([[1.0, 0], [0.0, 0], [-1.0, 0]])
    assert hf.amplitude_threshold(mesh, t, q) * 12 == pytest.approx(0.011432531462291617, abs=1e-10)


def test_event_step_partition():
    below = dict(sites=np.array([2, 2, 2, 2]), lift=np.zeros(4), steps=np.zeros((4, 2)))
    above = dict(
        sites=np.array([1, 1, 2, 2]),
        lift=np.zeros(4),
        steps=np.array([[1, 2], [-3, 4], [2, -2], [1, -2]]),
        switches=np.array([True, False, True, False]),
    )
    report = hf.event_budget(below, above)
    assert report["segments"]["switch"]["work"] == 3
    assert report["segments"]["changed"]["work"] == 1
    assert report["segments"]["original"]["work"] == -1
    assert report["difference"] == 3
    assert report["switch_steps"].tolist() == [1, 3]
    assert report["changed_site_intervals"].tolist() == [[0, 2]]


def test_diagnostic_residual_frequency():
    step = np.arange(900)
    y = np.sin(2 * np.pi * step[:, None] * [0.02, 0.03])
    report = ht.residual_spectrum(y, 0.0001, 9)
    np.testing.assert_allclose(report["frequency_Hz"], [200, 300])
    np.testing.assert_allclose(report["cycle_rms"], np.full((3, 2), np.sqrt(0.5)))
