"""Analytic force projections and an offline archive. No ASTRA binary required."""

import numpy as np
import pytest

from terra.output import save_json, sha256
from tools import orbit_forces as o
from tools.beam_orbit import TAU, checked_model, setup, trajectory
from tools.beam_orbit_audit import conjugate
from tools.neutral_mode import reference


@pytest.fixture(scope="module")
def mode():
    return reference()


@pytest.mark.parametrize("n", [167, 3316])
def test_integer_phases_and_independent_native_endpoint_check(n):
    t = np.arange(n + 1)
    ids = np.linspace(1, 7 * n, 7 * 16 + 1, dtype=int)[48:65] - 3 * n
    qhat = np.array([0.7j, 0.4 - 1j])
    fhat = np.array([2 - 0.83j, -0.7 + 0.6j])
    wave = np.exp((1j * TAU / n) * t[:, None])
    q = (wave * qhat).real
    f = 42 + (wave * fhat).real
    np.testing.assert_allclose(o.harmonic(ids, f[ids]), fhat, rtol=0, atol=1e-13)
    # Assuming equally spaced phases would bias even this exact first harmonic.
    assert np.linalg.norm(o.harmonic(np.arange(17), f[ids]) - fhat) > 1e-9
    coarse = np.sum((f[ids[1:]] + f[ids[:-1]]) * np.diff(q[ids], axis=0), axis=0) / 2
    assert np.linalg.norm(coarse / o.work(qhat, fhat, n)[:2] - 1) > 0.02
    # Arbitrary drift. Endpoint phase zero is repeated at a different load.
    f += np.random.default_rng(3).normal(size=f.shape)
    f[-1] += 5.5
    true, w, _ = conjugate(q, f, qhat)
    np.testing.assert_allclose(o.harmonic(t, f), true, atol=1e-13)
    np.testing.assert_allclose(o.work(qhat, true, n)[:2], w, atol=1e-13)
    pairs, jump = o.alias_terms(ids, f)
    np.testing.assert_allclose(pairs[:2], 0, atol=1e-13)
    np.testing.assert_allclose(
        pairs.sum(axis=0) + jump, true - o.harmonic(ids, f[ids]), rtol=0, atol=1e-13
    )
    # Directly inject the end jump, leaving every sample of the periodic part zero.
    excess = np.zeros_like(f)
    excess[-1] = f[-1] - f[0]
    expected = conjugate(q, excess, qhat)[0] - o.harmonic(ids, excess[ids])
    np.testing.assert_allclose(expected, jump, atol=1e-13)
    with pytest.raises(ValueError, match="increasing integer"):
        o.harmonic(np.sort(np.r_[ids, 0]), f[np.r_[ids, 0]])
    with pytest.raises(ValueError, match="increasing integer"):
        o.harmonic(ids + 1, f[ids])


def test_component_signs_and_displaced_mass(mode):
    cfg = setup(mode, "roma", 8, 0.05, cycles=1)
    _, d, mesh = checked_model(cfg, mode)
    x, y, z = mesh.points.T
    top = np.argmax(np.where(y == max(y), z, -np.inf))
    f = np.zeros((1, len(x), 3))
    f[0, top] = (2, 3, 4)
    split = o.project(d.phi, f)[0]
    assert split[0, d.count] == pytest.approx(2 * z[top])
    assert split[1, 0] == pytest.approx(3 * z[top] * d.slope[-1, 0])
    assert split[2, 0] == pytest.approx(-4 * d.h[-1, 0])
    assert split[2, d.count] == pytest.approx(-4 * (x[top] - d.beam.axis))
    assert not split[0, : d.count].any() and not split[1, d.count :].any()
    blocks = o.mass_blocks(d)
    q = np.array(mode["q_real"]) + 1j * np.array(mode["q_imag"])
    acceleration = -((TAU * mode["frequency_Hz"]) ** 2) * q
    direct = (d.solid.fluid_inertia @ (d._phi.T @ acceleration)).reshape(-1, 3)
    np.testing.assert_allclose(blocks @ acceleration, o.project(d.phi, direct[None])[0], atol=1e-12)
    w = o.work(q, blocks @ acceleration, 3316)
    np.testing.assert_allclose(w[:, 2], 0, atol=1e-13)
    np.testing.assert_allclose(w[:2], 0, atol=1e-13)
    assert abs(w[2, 0]) > 1e-6
    _, sharp, _ = checked_model(setup(mode, "sharp", 8, 0.05, cycles=1), mode)
    assert not o.mass_blocks(sharp).any()


def test_unseen_couples_change_work_without_changing_any_archived_load(mode):
    # Four tip nodes at the same spanwise station. The opposite couples have
    # zero resultant and zero generalized load at all times. One is axial,
    # one vertical. They vanish on the 16-interval clock but do opposite work.
    _, d, mesh = checked_model(setup(mode, "roma", 8, 0.05, cycles=1), mode)
    x, y, z = mesh.points.T
    tip = np.flatnonzero(y == max(y))
    ids = tip[[np.argmin(x[tip]), np.argmax(x[tip]), np.argmax(z[tip]), np.argmin(z[tip])]]
    assert len(set(ids)) == 4
    fore, aft, up, down = ids
    pair = np.zeros((4, 3))
    pair[:2, 2] = (1, -1)
    pair[2:, 0] = np.array([-1, 1]) * (x[aft] - x[fore]) / (z[up] - z[down])
    n = 160
    phase = TAU * np.arange(n + 1) / n
    force = (np.sin(phase) + np.sin(15 * phase))[:, None, None] * pair
    forces = o.project(d.phi[:, ids, :], force)
    np.testing.assert_allclose(force[::10], 0, atol=3e-13)
    np.testing.assert_allclose(force.sum(axis=1), 0, atol=1e-13)
    np.testing.assert_allclose(forces.sum(axis=1), 0, atol=1e-13)
    q = np.eye(len(d.K))[d.count]
    w = o.work(q, o.harmonic(np.arange(n + 1), forces), n)
    assert w[0, 1] == pytest.approx(-w[2, 1]) and abs(w[0, 1]) > 0.5
    sampled = o.harmonic(np.arange(0, n + 1, 10), forces[::10])
    np.testing.assert_allclose(o.work(q, sampled, n), 0, atol=1e-13)


def test_alias_flags_and_signed_compliance_balance():
    n = 160
    t = np.arange(n + 1)
    ids = t[::10]
    K = np.diag([4.0, 5.0])
    mode = np.array([1.0, 1.0])
    target = np.array([1j, -1j])
    assert o._high_fraction(K, np.full((n + 1, 2), 1.1)) is None
    for order in (1, 15):
        f = np.sin(order * TAU * t / n)[:, None] * np.array([1.0, 0.0])
        components = np.zeros((len(ids), 3, 2))
        components[:, 2] = f[ids]
        raw = o.harmonic(t, f)
        estimate = o.harmonic(ids, components)
        test = o.sampling(mode, K, ids, components, f, raw, estimate, target)
        if order == 1:
            assert test["warnings"] == []
        else:
            alias = test["sampling_error_by_frequency"]["saved"]
            assert alias["leading_bins"]["15"]["total_J"] == pytest.approx(-n * np.sin(TAU / n) / 2)
            assert abs(alias["other_bins"]["total_J"]) < 1e-13
            assert {"work_closure", "shifted_clock", "force_closure", "high_variance"} <= set(
                test["warnings"]
            )
            # Splitting the same 16 samples cannot detect every alias.
            assert "split_frames" not in test["warnings"]
    sampled = np.zeros((3, 2), complex)
    sampled[0, 1] = 2j
    sampled[2] = target
    raw = target + np.array([0, 1j])
    d = o.account(mode, n, K, raw, sampled, np.zeros_like(sampled), target)
    assert d["compliance_signed_projection"]["x"] == pytest.approx(2)
    assert d["compliance_signed_projection"]["unassigned"] == pytest.approx(-1)
    assert d["difference_terms"]["unassigned"]["total_J"] == pytest.approx(
        -d["difference"]["total_J"]
    )
    zero = o.account(mode, n, K, target, sampled, np.zeros_like(sampled), target)
    assert all(x is None for x in zero["compliance_signed_projection"].values())


def test_archive_through_tables_and_tampering(mode, tmp_path):
    folder = tmp_path / "manufactured"
    folder.mkdir()
    cfg = setup(mode, "roma", 8, 0.05, cycles=1)
    c, d, mesh = checked_model(cfg, mode)
    n = cfg["steps_per_period"]
    q, v, a = trajectory(mode, cfg["angle_deg"], n, c.steps)
    t = np.arange(1, c.steps + 1)
    phase = TAU * t / n
    # One spatial force with known phases. A nonzero mean contributes no
    # work on the closed path, even when the stored phases are irregular.
    load = np.column_stack((1 + 0.13 * np.sin(phase), 0.16 * np.cos(phase), np.sin(phase + 0.42)))
    x, y, z = mesh.points.T
    top = np.argmax(np.where(y == max(y), z, -np.inf))
    Q = load @ d.phi[:, top, :].T
    avg = 0.5 * (Q + np.vstack((np.zeros(Q.shape[1]), Q[:-1])))
    w = avg * np.diff(q, axis=0)
    norm = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.chord_m * c.span_m
    columns = dict(
        step=t,
        time_s=t * c.dt,
        inlet_m_s=t * 0 + c.speed_m_s,
        drag_N=load[:, 0],
        side_N=load[:, 1],
        lift_N=load[:, 2],
        CD=load[:, 0] / norm,
        CL=load[:, 2] / norm,
        axis_z_m=-q[1:] @ d.h[-1],
        twist_deg=np.rad2deg(q[1:] @ d.theta[-1]),
        bend_J=w[:, :4].sum(axis=1),
        twist_J=w[:, 4:].sum(axis=1),
        power_defect_W=t * 0,
        **{f"Q{i}_Nm": v for i, v in enumerate(Q.T)},
    )
    np.savetxt(
        folder / "history.csv",
        np.column_stack(list(columns.values())),
        delimiter=",",
        comments="",
        header=",".join(columns),
    )
    frames = np.linspace(1, c.steps, c.snapshots, dtype=int)
    nodal = np.zeros((len(frames), len(x), 3))
    nodal[:, top] = load[frames - 1]
    np.savez(
        folder / "motion.npz",
        q=q,
        v=v,
        a=a,
        step=frames,
        node_force_N=nodal,
        K=d.K,
        M=d.dry_M,
        M_displaced=d.M_displaced,
        points=mesh.points,
    )
    save_json(folder / "case.json", cfg)
    save_json(folder / "status.json", dict(status="complete", samples=c.steps))
    save_json(folder / "summary.json", dict(motion_sha256=sha256(folder / "motion.npz")))
    save_json(
        folder / "metadata.json",
        dict(
            reference=mode,
            astra=c.flow_options,
            astra_sha256="fixture",
            source_sha256="fixture",
            driver_sha256="fixture",
        ),
    )
    result = o.report([folder])
    save_json(tmp_path / "report.json", result)
    rec = result["runs"][folder.name]
    assert rec["cycles_with_warnings"] == []
    assert rec["mean"]["compliance_unassigned_over_reference"] < 1e-11
    assert rec["cycles"][0]["period"] == 4
    assert rec["mean"]["all_raw"]["total_J"] == pytest.approx(w[-n:].sum())
    assert max(abs(rec["cycles"][0]["sampling"]["nominal_phase_error_deg"])) > 0
    assert "manufactured" in o.tables(result)
    columns["Q2_Nm"][frames[-2] - 1] += 1
    np.savetxt(
        folder / "history.csv",
        np.column_stack(list(columns.values())),
        delimiter=",",
        comments="",
        header=",".join(columns),
    )
    with pytest.raises(ValueError, match="generalized force"):
        o.analyze(folder, mode)
    save_json(folder / "summary.json", dict(motion_sha256="tampered"))
    with pytest.raises(ValueError, match="checksum"):
        o.analyze(folder, mode)


def test_figure_requires_correct_work_sums_and_matched_clocks(mode):
    records = []
    for i in range(4):
        values = np.array([[0, 2], [1, 0], [-2, 4], [0, i]]) * 1e-6
        parts = np.column_stack((values, values.sum(axis=1)))
        records.append(
            dict(
                period=4 + i,
                difference_terms={k: o._entry(w) for k, w in zip((*o.AXES, "unassigned"), parts)},
                all_corrected=o._entry(parts.sum(axis=0)),
                vortex=o._entry(np.zeros(3)),
            )
        )
    avg = dict(records[0])
    avg["difference_terms"] = dict(
        avg["difference_terms"], unassigned=o._entry([0, 1.5e-6, 1.5e-6])
    )
    avg["all_corrected"] = o._entry([-1e-6, 7.5e-6, 6.5e-6])
    run = dict(settings=setup(mode, "sharp", 16, 0.05), cycles=records, mean=avg)
    result = dict(reference=mode, runs={"test": run})
    assert o.plot_data(result)["sharp"][-1, 3, 2] == pytest.approx(1.5)
    records[0]["all_corrected"]["total_J"] += 1
    with pytest.raises(ValueError, match="Cartesian work"):
        o.plot_data(result)
    run["settings"]["beam"]["offset_dx"] = 0.1
    with pytest.raises(ValueError, match="matched"):
        o.plot_data(result)
