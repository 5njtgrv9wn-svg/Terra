"""Offline AGREE checks, plus optional local-file regression. No network or CFD."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from tools import agree_analysis as analysis
from tools import agree_data as ag
from tools import agree_orbit as driver


def cycle(size=589):
    phase = 2 * np.pi * np.arange(size) / size
    return SimpleNamespace(angle=0.2 + 0.1 * np.sin(phase), cm=0.4 * np.cos(phase), n_up=size // 2)


def test_local_data_digest_protects_user_files(tmp_path, monkeypatch):
    monkeypatch.setattr(ag, "HASHES", {"guide.pdf": hashlib.sha256(b"ok").hexdigest()})
    with pytest.raises(FileNotFoundError):
        ag.verify(tmp_path)
    path = tmp_path / "guide.pdf"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        ag.verify(tmp_path, download=True)
    assert path.read_bytes() == b"changed"
    path.write_bytes(b"ok")
    ag.verify(tmp_path)


def test_fetch_uses_fixed_https_and_accepts_only_hash_matched_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(ag, "HASHES", {"guide.pdf": hashlib.sha256(b"ok").hexdigest()})
    seen = []

    def fake(args, **opts):
        seen.append(args[-1])
        assert args[0] == "curl" and "=https" in args and opts["capture_output"]
        return SimpleNamespace(returncode=0, stdout=b"bad" if len(seen) == 1 else b"ok")

    monkeypatch.setattr(ag.subprocess, "run", fake)
    ag.verify(tmp_path, download=True)
    assert len(seen) == 2
    assert all(url.startswith("https://zenodo.org/") and "21827701" in url for url in seen)
    assert (tmp_path / "guide.pdf").read_bytes() == b"ok"
    ag.verify(tmp_path, download=True)
    assert len(seen) == 2


def test_paired_spline_retains_input_and_round_nose():
    x = np.linspace(0, 1, 26) ** 2
    z = 0.09 * np.sqrt(np.clip(np.sin(np.pi * x), 0, 1))
    z[-1] = 0.0
    top = np.column_stack((x, z))
    table = np.vstack((top[::-1], top[1:] * [1, -1]))
    vertices = ag.geometry(table)
    np.testing.assert_array_equal(vertices[::4], table[:-1])
    np.testing.assert_array_equal(vertices[100], [0.0, 0.0])
    with pytest.raises(ValueError, match="ordering"):
        ag.geometry(table[::-1])
    # Radius inferred from three closely separated positions at the nose.
    dense = ag.geometry(table, subdivisions=500)
    i = len(dense) // 2
    left, right = dense[[i - 1, i + 1]]
    radius = (
        np.linalg.norm(left)
        * np.linalg.norm(right)
        * np.linalg.norm(right - left)
        / (2 * abs(np.linalg.det([left, right])))
    )
    assert radius == pytest.approx(ag.LE_RADIUS, rel=0.02)


def test_nearest_angles_only_on_initial_sweep():
    table = np.array([[4.1, 1], [15.86, 2], [20.24, 3], [23, 4], [20, 5]])
    assert ag.static_rows(table)[20][1] == 3
    with pytest.raises(ValueError, match="static reference"):
        ag.static_rows(table[1:])


def test_static_blocks_exclude_startup_and_transfer_to_elastic_axis():
    c = driver.Case("static4", 20, "wide")
    ref = SimpleNamespace(static={4: [4.18, 0.7, 0.03, -0.06]})
    force = np.array([0.6, 0.04, -0.05])
    hist = {}
    pres = {"step": np.linspace(0, c.steps, 17)}
    for name, level in zip(("CL", "CD", "CM_quarter"), force):
        hist[name] = np.full(c.steps, level)
        pres[name + "_extrap"] = np.where(pres["step"] <= c.hold, 12.0, level)
        pres[name + "_near"] = pres[name + "_extrap"] * 0.9
    arm = driver.quarter(np.deg2rad(4.18)) / ag.CHORD
    cm = force[2] + arm[1] * force[1] - arm[0] * force[0]
    hist["CM_ea"] = np.full(c.steps, cm)
    item = analysis.static(c, ref, hist, pres)
    assert item["pressure_samples"] == 8
    assert item["coefficients"]["CL"]["four_block_means"] == pytest.approx([0.6] * 4)
    assert item["post_hoc_cm_ea"]["mean_pressure"] == pytest.approx(cm)
    normal = driver.rotate(force[:2][::-1], -np.deg2rad(4.18))[1]
    assert item["post_hoc_pressure_resultant_x_c"]["mean_pressure"] == pytest.approx(
        0.25 - force[2] / normal
    )
    assert item["coefficients"]["CD"]["mean_far"] == pytest.approx(0.04 * 1.25 / 1.5)
    assert item["coefficients"]["CD"]["total_minus_extrap"] == pytest.approx(0.0)
    hist["CM_ea"][-1] = 1.0
    with pytest.raises(ValueError, match="axis transfer"):
        analysis.static(c, ref, hist, pres)


def test_angle_only_fourier_and_signed_ordered_area():
    ref = cycle()
    phase = np.linspace(0, 2 * np.pi, 54)
    a, w, accel = ag.evaluate(ag.fit_angle(ref.angle), phase)
    np.testing.assert_allclose(a, 0.2 + 0.1 * np.sin(phase), atol=1e-13)
    np.testing.assert_allclose(w, 0.1 * ag.OMEGA * np.cos(phase), atol=1e-12)
    np.testing.assert_allclose(accel, -0.1 * ag.OMEGA**2 * np.sin(phase), atol=1e-11)
    integral = ag.closed_work(ref.angle, ref.cm)
    assert integral == pytest.approx(np.pi * 0.04, rel=2e-5)
    assert ag.closed_work(ref.angle[::-1], ref.cm[::-1]) == pytest.approx(-integral)
    assert ag.closed_work(ref.angle, ref.cm + 3.0 + 4.0 * ref.angle) == pytest.approx(integral)


def test_prescribed_motion_uses_only_angle_and_ramp_derivative():
    c = driver.Case("orbit", 20, "tunnel")
    assert c.period * c.dt * ag.FREQ == pytest.approx(1.0)
    assert c.q == pytest.approx(ag.Q)
    assert c.speed * c.dt / c.h <= c.lattice_speed
    ref = cycle()
    a, w = driver.waveform(c, ref)
    assert np.all(w[: c.hold + 1] == 0)
    assert np.all(a[: c.hold + 1] == a[0])
    np.testing.assert_array_equal(a[-c.period :], a[-2 * c.period : -c.period])
    np.testing.assert_allclose((a[2:] - a[:-2]) / (2 * c.dt), w[1:-1], atol=3e-6)
    ref.cm[:] = 900.0
    np.testing.assert_array_equal(driver.waveform(c, ref)[0], a)


def test_nominal_and_lower_speed_controls_share_physical_schedule():
    low = driver.Case("orbit", 40, "tunnel", lattice_speed=0.025)
    fine = driver.Case("orbit", 80, "tunnel")
    assert low.period == fine.period == 16366
    assert low.steps == fine.steps == 179295
    assert low.dt == fine.dt
    assert low.options()["ramp_steps"] == fine.options()["ramp_steps"]
    for c in (low, fine):
        config = c.options()
        nx, ny, nz = config["shape"]
        assert (nx - 1) * c.h == pytest.approx(3.75)
        assert ny == 1
        assert nz * c.h == pytest.approx(2 * ag.WIDTH)
        assert c.q * ag.CHORD**2 * ag.SPAN == pytest.approx(64.0475)
    with pytest.raises(ValueError, match="multiple of ten"):
        driver.Case("orbit", 128, "tunnel")


@pytest.mark.parametrize("domain", ["tunnel", "wide"])
def test_moving_geometry_signed_moment_quarter_transfer_and_virtual_work(domain):
    c = driver.Case("orbit", 20, domain)
    section = np.array([[1.0, 0.0], [0.30, 0.11], [0.0, 0.0], [0.30, -0.08]])
    body = driver.Section(c, section)
    a, w = 0.4, 2.3
    p, v = body.state(a, w)
    assert p[2, 2] > p[0, 2]
    assert p[4, 1] == c.h
    assert p[0, 1] == 0.0
    dp = body.state(a + w * 1e-7, w)[0] - body.state(a - w * 1e-7, w)[0]
    np.testing.assert_allclose(dp / (2e-7), v, atol=2e-9)
    triangles = p[body.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    center = np.zeros_like(normals)
    center[8:, 2] = ag.WIDTH
    assert np.all(np.sum(normals * (triangles.mean(axis=1) - center), axis=1) > 0)
    f = np.zeros_like(p)
    f[2] = [0.4, 0.0, 2.0]
    if c.tunnel:
        f[8:] = f[:8] * driver.REFLECT
        np.testing.assert_allclose(p[8:, 2] + p[:8, 2], ag.WIDTH)
    diag = dict(
        ib_body_work=np.sum(f * v) * c.dt,
        links=12,
        fallback_links=0,
        covered_sites=0,
        uncovered_sites=0,
        wall_mass_error=0.0,
    )
    row = dict(zip(driver.HISTORY, driver.loads(c, p, f, a, w, diag)))
    moment = np.cross(p[2], f[2])[1]
    q = driver.quarter(a)
    quarter_moment = np.cross(p[2] - [q[0], 0, q[1]], f[2])[1]
    scale = c.q * c.h * ag.CHORD**2
    assert row["CM_ea"] == pytest.approx(moment / scale)
    assert row["CM_quarter"] == pytest.approx(quarter_moment / scale)
    assert row["mirror_dCM"] == 0.0
    assert row["work_J"] == pytest.approx(moment * w * c.dt * ag.SPAN / c.h)
    with pytest.raises(ArithmeticError, match="power"):
        driver.loads(c, p, f, a, w, dict(diag, ib_body_work=1.0))


def test_pressure_only_bilinear_quadrature_affine_field_and_mask():
    # Divergence theorem gives net force -area*grad(p), applied at the centroid.
    h, centroid, pivot = 0.04, np.array([0.13, -0.16]), np.array([0.08, 0.01])
    rectangle = (
        driver.rotate(np.array([[-0.25, -0.1], [0.25, -0.1], [0.25, 0.1], [-0.25, 0.1]]), 0.21)
        + centroid
    )
    mask = np.zeros((71, 1, 71), bool)
    origin = np.array([-1.43, 0.02, -1.39])
    sites, matrix = driver.pressure_rule(rectangle, pivot, h, origin, mask)
    np.testing.assert_allclose(matrix.sum(axis=1), 0.0, atol=1e-15)
    grad = np.array([2.35, -7.5])
    p = 34 + (origin + h * sites)[:, ::2] @ grad
    coeff = np.einsum("jiq,i->jq", matrix, p)
    fx, fz = -0.1 * grad
    x, z = centroid - pivot
    expected = [fz, fx, z * fx - x * fz]
    np.testing.assert_allclose(2.5 * coeff[0] - 1.5 * coeff[1], expected, atol=1e-13)
    mask[tuple(sites[0])] = True
    with pytest.raises(ValueError, match="outside the fluid"):
        driver.pressure_rule(rectangle, pivot, h, origin, mask)


def test_orbit_order_signed_work_and_complex_phase():
    ref = cycle()
    c = driver.Case("orbit", 20, "tunnel")
    angle, rate = driver.waveform(c, ref)
    cm = 0.4 * rate / (0.1 * ag.OMEGA)
    zero = np.zeros_like(cm)
    history = dict(
        angle_rad=angle,
        rate_rad_s=rate,
        CM_ea=cm,
        CM_quarter=cm,
        CL=zero,
        CD=zero,
        work_J=ag.TORQUE * cm * rate * c.dt,
        covered=zero,
        uncovered=zero,
    )
    report, _ = analysis.orbit(c, ref, history)
    assert report["mean_closed_J"] == pytest.approx(ag.TORQUE * np.pi * 0.04, rel=1e-6)
    assert report["cm_fund_phase_error_deg"] == pytest.approx(0.0, abs=1e-10)
    assert report["cm_fund_amplitude_ratio"] == pytest.approx(1.0)
    assert report["phase_bin_rmse_cm"] < 0.001
    assert report["same_sign_all_cycles"]
    assert report["mean_power_W"] == pytest.approx(report["mean_closed_J"] * ag.FREQ)
    assert report["moment_first_harmonic_Nm"] == pytest.approx(0.4 * ag.TORQUE)
    assert report["post_hoc_transfer"]["quarter"]["work_J"] == pytest.approx(
        report["mean_closed_J"]
    )
    with pytest.raises(ValueError):
        analysis.phase_bins([1, 2], 3)


def test_linearized_flat_plate_and_positive_camber():
    x = np.linspace(0, 1, 26)
    plate = np.column_stack((x, np.zeros_like(x)))
    limit = analysis.attached_limit(np.vstack((plate[::-1], plate[1:])), 0.06)
    assert limit["CL"] == pytest.approx(2 * np.pi * 0.06)
    assert limit["CM_quarter"] == 0
    plate[:, 1] = 0.1 * x * (1 - x)
    cambered = analysis.attached_limit(np.vstack((plate[::-1], plate[1:])), 0)
    assert cambered["zero_lift_deg"] < 0
    assert cambered["CL"] == pytest.approx(0.1 * np.pi, rel=0.01)
    assert cambered["CM_quarter"] == pytest.approx(-0.025 * np.pi, rel=0.01)


@pytest.mark.parametrize("n", [31, 60])
def test_sample_harmonics_split_signed_loop_exactly(n):
    phase = 2 * np.pi * np.arange(n) / n
    signal = np.sin(phase) + 0.2 * np.sin(7 * phase)
    moment = 0.5 * np.cos(phase) - 0.1 * np.cos(7 * phase)
    work = analysis.harmonic_work(signal, moment)
    assert work["first_five_J"][0] == pytest.approx(0.25 * n * ag.TORQUE * np.sin(2 * np.pi / n))
    assert work["rest_J"] < 0
    assert sum(work["first_five_J"]) + work["rest_J"] == pytest.approx(
        ag.TORQUE * ag.closed_work(signal, moment)
    )


def test_persistent_link_lag_is_only_the_direct_recurrence():
    n = 4092
    g = 0.0
    cycle = []
    for f in np.cos(2 * np.pi * np.arange(2 * n) / n):
        g = (f + g) / 2.0
        cycle.append(g)
    expected = analysis.persistent_link(n)
    harmonic = analysis.fundamental(np.asarray(cycle[-n:]))
    assert expected["gain"] == pytest.approx(abs(harmonic), abs=1e-13)
    assert expected["phase_deg"] == pytest.approx(np.angle(harmonic, deg=True), abs=1e-12)


def test_symmetry_gates_and_window():
    c = driver.Case("orbit", 20, "tunnel")
    sig = np.zeros(c.steps)
    fields = dict(
        step=np.array([1, c.steps]),
        max_lattice_Mach=np.array([2.0, 0.12]),
        max_abs_density_fraction=np.array([0.09, 0.01]),
        wall_normal_rms_over_U=np.array([1.0, 0.009]),
        wall_normal_max_over_U=np.array([1.0, 0.021]),
    )
    hist = dict(
        links=np.ones(c.steps),
        fallback=sig,
        work_defect_J=sig,
        wall_mass_error_kg=sig,
        mirror_dCM=sig.copy(),
        mirror_dCL=sig,
    )
    assert analysis.diagnostics(c, hist, fields)["passes_tunnel_check"]
    hist["mirror_dCM"][:] = 0.011
    assert not analysis.diagnostics(c, hist, fields)["passes_tunnel_check"]
    hist["mirror_dCM"][:] = 0
    fields["wall_normal_rms_over_U"][:] = 0.02
    assert not analysis.diagnostics(c, hist, fields)["passes_tunnel_check"]


@pytest.mark.parametrize("pilot,completed", [(True, True), (False, False)])
def test_incomplete_or_timing_output_excluded(tmp_path, pilot, completed):
    case = driver.Case("orbit", 20, "tunnel", pilot=pilot)
    (tmp_path / "meta.json").write_text(json.dumps(dict(case=asdict(case), completed=completed)))
    with pytest.raises(ValueError, match="timing pilot or incomplete"):
        analysis.checked(tmp_path, None)


def test_local_agree_v2_if_present():
    if not ag.DATA.is_dir():
        pytest.skip("optional AGREE authors' data absent")
    ref = ag.reference()
    # Independently transcribed NACA Report 824 station/ordinate pairs.
    # [x_upper, z_upper, x_lower, z_lower], each in units of 0.001% chord.
    source = np.loadtxt(ag.DATA / "naca643418.dat", skiprows=1)
    table = np.rint(1e5 * np.column_stack((source[25::-1], source[25:]))).astype(int)
    digest = hashlib.sha256(json.dumps(table.tolist(), separators=(",", ":")).encode()).hexdigest()
    assert digest == "03b5f138a6da457059ca053bfedb15e00ee3a62a7ccb6f560da01ca8b8155248"
    summary = ref.report()
    assert summary["geometry"]["depth_c"] == pytest.approx(0.18001, abs=1e-5)
    assert summary["geometry"]["area_c2"] == pytest.approx(0.11251523, abs=1e-7)
    assert summary["dynamic"]["loop_J"] == pytest.approx(3.4178357503)
    assert summary["dynamic"]["fits"][5]["damping_loss_J"] == pytest.approx(3.3495613676)
    assert ref.static[20][0] == pytest.approx(20.24545978)
