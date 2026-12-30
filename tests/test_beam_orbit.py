"""Prescribed motion, conjugate force phasing and a moving boundary on the 3-D grid."""

import json

import numpy as np
import pytest

from terra.output import sha256
from tools.beam_orbit import (
    SETTLE,
    LinkBoundary,
    axis_load,
    checked_model,
    setup,
    sharp_skin,
    trajectory,
    wall_step,
    wetted_surface,
)
from tools.beam_orbit_audit import _check_axes, analyze_cycle, balance, common_prefix, conjugate
from tools.neutral_mode import reference


def test_motion_is_smooth_and_exactly_periodic():
    ref = reference()
    cfg = setup(ref, "sharp", 16, 0.05)
    n = cfg["steps_per_period"]
    c, d, _ = checked_model(cfg, ref)
    q, v, a = trajectory(ref, 0.05, n, c.steps)
    for p in (q, v, a):
        np.testing.assert_array_equal(p[: n + 1], 0)
        np.testing.assert_array_equal(p[2 * n : -n], p[3 * n :])
    np.testing.assert_allclose(q[SETTLE * n] @ d.theta[-1], np.deg2rad(0.05), atol=1e-16)
    for u, du in ((q, v), (v, a)):
        fd = (u[2:] - u[:-2]) / (2 * c.dt)
        # Across the C2 joins finite differencing v has an O(dt) local error.
        interior = np.arange(1, c.steps)
        valid = (interior != n) & (interior != 2 * n)
        assert np.linalg.norm((fd - du[1:-1])[valid]) / np.linalg.norm(du) < 2e-6
        assert np.max(abs(fd - du[1:-1])) < 0.0003 * np.max(abs(du))
    assert np.max(abs(np.diff(q, axis=0) / c.dt - (v[1:] + v[:-1]) / 2)) < 1e-7
    for key, value in (("cycles", 0), ("angle", 0), ("offset", 0.6), ("lattice", 0.25)):
        with pytest.raises(ValueError):
            setup(ref, **dict(dict(wall="roma", level=16, angle=0.05), **{key: value}))


@pytest.mark.parametrize("n", [61, 64, 3316])
def test_work_from_force_phase_includes_both_endpoints(n):
    phi = np.exp(2j * np.pi * np.arange(n + 1) / n)[:, None]
    mode = np.array([1 + 2j, 0.3 - 0.5j])
    # Both torsion and bending have reactive parts.
    F = np.array([2 + 0.5j, -0.6 - 0.25j])
    q = (phi * mode).real
    force = (phi * F).real + np.array([1.0, 2.0])
    test, w, e = conjugate(q, force, mode)
    np.testing.assert_allclose(test, F, rtol=2e-14, atol=1e-14)
    np.testing.assert_allclose(w, np.pi * np.sinc(2 / n) * (mode.conj() * F).imag, atol=2e-13)
    assert e < 1e-13
    force[-1] += 8.5
    test, w, e = conjugate(q, force, mode)
    assert e > 0.01
    # Only the final endpoint changed. Its half weight belongs to the
    # last interval midpoint, half a step before phase zero.
    np.testing.assert_allclose(test, F + 8.5 / n * (1 + 1j * np.tan(np.pi / n)), atol=2e-13)
    expected = np.pi * np.sinc(2 / n) * (mode.conj() * F).imag
    expected += (8.5 / 2) * (q[-1] - q[-2])
    np.testing.assert_allclose(w, expected, atol=2e-13)
    with pytest.raises(ValueError, match="orbit"):
        conjugate(2 * q, force, mode)


def test_displaced_gas_changes_components_but_performs_no_net_cycle_work():
    n = 140
    mode = np.array([1, 1j])
    target = 1j * mode
    phi = np.exp(2j * np.pi * np.arange(n + 1) / n)[:, None]
    q = (phi * mode).real
    correction = -q @ np.array([[1, 0.3], [0.3, 0.25]])
    force = (phi * target).real - correction
    data = analyze_cycle(q, force, correction, mode, target, np.eye(2))
    assert data["raw"]["total_J"] == pytest.approx(data["exterior"]["total_J"])
    assert abs(data["raw"]["bending_J"] - data["exterior"]["bending_J"]) > 0.9
    assert data["relative_error_compliance_norm"] < 1e-13
    with pytest.raises(ValueError, match="displaced mass"):
        analyze_cycle(q, force, -force, mode, target, np.eye(2))


@pytest.mark.parametrize("eta", [-0.015, 0, 0.07])
def test_work_balance_alone_cannot_enforce_equilibrium(eta):
    q = np.array([1 + 1.5j, 0.55j])
    n = 37
    M = np.array([[2.5, -1.0], [-1.0, 1.0]])
    K = np.diag([8.0, 12.0])
    omega = 1.2
    phi = np.exp(2j * np.pi * np.arange(n + 1) / n)[:, None]
    F = (K - omega**2 * M + 2j * eta * omega**2 * M) @ q
    for extra in (0.0, 0.15):
        # Adding a real symmetric stiffness changes the required forces,
        # with zero change to the work for this path.
        applied = F + extra * omega**2 * M @ q
        force = (phi * applied).real
        stats = analyze_cycle((phi * q).real, force, np.zeros_like(force), q, F, K)
        b = balance(stats, q, omega, n, M, K)
        assert b["work_balance_eta"] == pytest.approx(eta, abs=1e-14)
        assert b["in_phase_excess_over_inertia"] == pytest.approx(extra, abs=1e-14)
        if extra:
            assert b["remaining_relative_load"] > 0.01
        else:
            assert b["remaining_relative_load"] < 1e-14
        with pytest.raises(ValueError, match="scale"):
            balance(stats, q, omega, n, -M, K)
        stats["exterior"]["total_J"] += 1e-6
        with pytest.raises(ValueError, match="equivalent damper"):
            balance(stats, q, omega, n, M, K)


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["sharp", "roma", "bao5"])
def test_moving_orbit_transfer_on_live_grid(wall):
    astra = pytest.importorskip("astra_les")
    ref = reference()
    cfg = setup(ref, wall, 10, 0.05)
    cfg["beam"].update(shape=[10, 12, 2], clearance=[1, 1, 0.8, 1], ramp_steps=8)
    c, d, m = checked_model(cfg, ref)
    n = cfg["steps_per_period"]
    q, v, _ = trajectory(ref, 0.05, n, c.steps)
    surface = sharp_skin(m, c) if wall == "sharp" else wetted_surface(m, c.marker_dx * c.dx)
    with astra.Flow(**c.flow_options) as flow:
        boundary = LinkBoundary(flow, surface) if wall == "sharp" else flow
        for i in range(2 * n, 2 * n + 12):
            Q, nodal, gap = wall_step(d, q[i], v[i], surface, boundary)
            np.testing.assert_allclose(Q, d._phi @ nodal.ravel(), atol=1e-14)
            np.testing.assert_allclose(Q, axis_load(d, nodal).sum(axis=0), atol=1e-14)
            assert abs(gap) < 1e-13
        assert np.linalg.norm(Q) > 0 and flow.step == 12


def test_directional_archive_resists_a_silent_axis_mix(tmp_path):
    ref = reference()
    cfg = setup(ref, "roma", 16, 0.05, directional=True, cycles=12)
    _, d, m = checked_model(cfg, ref)
    nodal = np.random.default_rng(12).normal(size=(8, len(m.points), 3))
    load = np.array([axis_load(d, f) for f in nodal])
    total = np.array([d.generalized_load(None, f) for f in nodal])
    saved = np.array([1, 4, 8])
    archive = tmp_path / "direction.npz"

    def check():
        _check_axes(
            tmp_path, d.phi, {"direction_sha256": sha256(archive)}, total, saved, nodal[saved - 1]
        )

    np.savez_compressed(archive, Q_axis_Nm=load)
    check()
    np.savez_compressed(archive, Q_axis_Nm=load[:, ::-1])
    with pytest.raises(ValueError, match="projection"):
        check()
    load[6, 0, 0] -= 0.1
    np.savez_compressed(archive, Q_axis_Nm=load)
    with pytest.raises(ValueError, match="axis sum"):
        check()
    with pytest.raises(ValueError, match="checksum"):
        _check_axes(tmp_path, d.phi, {"direction_sha256": ""}, total, saved, nodal[saved - 1])


def test_common_prefix_requires_identical_records_and_full_length(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for p, n in ((a, 4), (b, 12)):
        p.mkdir()
        cfg = dict(
            beam=dict(steps=n + 3, snapshots=n),
            periods_scored=n,
            steps_per_period=1,
            directional=(p == b),
        )
        (p / "case.json").write_text(json.dumps(cfg))
        (p / "metadata.json").write_text(
            json.dumps(dict(reference={}, astra={}, astra_sha256="x", source_sha256="y"))
        )
        (p / "status.json").write_text(json.dumps(dict(status="complete", samples=n + 3)))
        (p / "history.csv").write_text("time\n" + "".join(f"{i}\n" for i in range(n + 3)))
    assert common_prefix(a, b)["prefix_steps"] == 7
    path = b / "history.csv"
    record = path.read_text()
    path.write_text(record[:-3])
    with pytest.raises(ValueError, match="lengths"):
        common_prefix(a, b)
    path.write_text(record.replace("6\n", "0\n"))
    with pytest.raises(ValueError, match="differs"):
        common_prefix(a, b)
    path.write_text("")
    with pytest.raises(ValueError, match="differs"):
        common_prefix(a, b)
