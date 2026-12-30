"""Manufactured arm and inertia checks. No flows or mechanical trials."""

import json

import numpy as np
import pytest

from terra.beam_rotation import RotatingBeam
from terra.beam_wing import BeamDynamics, beam_case
from terra.output import save_json
from tools.beam_arms import Arms, _modes, _project, _stats, _tip_terms, compare
from tools.beam_study import case


def _spec(motion="linear", count=2):
    cfg = case("roma", control="rotating" if motion == "rotating" else "one")
    # A short native clock for an algebraic fixture spanning 1.5 s.
    cfg.update(
        speed_m_s=0.18288,
        cells_per_chord=8,
        shape=[10, 8, 2],
        steps=120,
        snapshots=119,
        ramp_steps=3,
        beam_shapes=count,
        modal_damping=0.013,
    )
    args = dict(cfg)
    del args["kind"]
    c, b, k, damping = beam_case(args)
    return cfg, (c, c.structural_geometry, b, k, damping)


def test_signed_drag_moment_and_spanwise_tension():
    d = BeamDynamics(*_spec()[1])
    arms = Arms(d)
    k = d.count
    tip = (arms.row == len(d.y) - 1) & (abs(arms.z) < 1e-12)
    before = np.flatnonzero(tip & (arms.xi < 0))[0]
    after = np.flatnonzero(tip & (arms.xi > 0))[0]
    q = np.zeros(2 * k)
    q[k] = 0.2
    zero = np.zeros_like(q)
    J, _, _ = arms.frame(q, zero, zero)
    for node, fx in ((before, 3.0), (after, -4.0), (after, 2.0)):
        f = np.zeros_like(d.solid.points)
        f[node, 0] = fx
        expected = -arms.xi[node] * fx
        assert arms.tangent(f)[0, k, k] == pytest.approx(expected)
        assert _project(d.phi, f)[k] == pytest.approx(0.0, abs=1e-14)
        assert _project(J, f)[k] == pytest.approx(expected * np.sin(q[k]))
        assert np.allclose(_project(J, f)[:k], 0)
    # A positive spanwise tip load opposes projected shortening.
    f = np.zeros_like(d.solid.points)
    f[after, 1] = 1.0
    gy = arms.tangent(f)[1]
    assert np.linalg.eigvalsh(gy[:k, :k])[-1] < 0
    assert gy[0, k] == pytest.approx(-arms.xi[after] * d.slope[-1, 0])


def test_finite_rotation_and_hessian_against_independent_motion():
    _, spec = _spec("rotating")
    d = RotatingBeam(*spec)
    arms = Arms(BeamDynamics(*spec))
    rng = np.random.default_rng(363)
    q = np.array([0.25, -0.14, 0.6, 0.08])
    v, a = rng.normal(size=(2, 4))
    J, acceleration, dry = arms.frame(q, v, a)
    M, g = d.inertia(q, v, dry=True)
    np.testing.assert_allclose(J, d.jacobian(q), atol=5e-13)
    np.testing.assert_allclose(acceleration, d._state(q, v, a).a, atol=5e-13)
    np.testing.assert_allclose(dry, M @ a + g, atol=3e-13)
    force = rng.normal(size=d.solid.points.shape)
    eps = 2e-5
    change = (d.jacobian(eps * q) - d.jacobian(-eps * q)) / (2 * eps)
    G = arms.tangent(force)
    np.testing.assert_allclose(G, G.transpose(0, 2, 1), atol=2e-13)
    np.testing.assert_allclose(G @ q, np.einsum("inc,nc->ci", change, force), atol=5e-10)
    path = np.vstack((q, v, a, q))
    loads = path @ G.sum(axis=0).T
    work = np.sum(0.5 * (loads[1:] + loads[:-1]) * np.diff(path, axis=0))
    assert abs(work) < 1e-12


def _integral(z, dt):
    return np.vstack((np.zeros(z.shape[1:]), np.cumsum((z[:-1] + z[1:]) * (dt / 2), axis=0)))


def test_positive_axial_tangent_reduces_torsion_frequency():
    M = np.diag([2.0, 3.0])
    K = np.diag([8.0, 27.0])
    G = np.zeros((3, 2, 2))
    G[0, 1, 1] = 3.0
    modes = _modes(M, K, G)
    np.testing.assert_allclose(modes["reference_twist_energy_fraction"], [0, 1])
    np.testing.assert_allclose(modes["reference"]["squared_omega_s2"], [4, 9])
    change = modes["axial_only"]
    np.testing.assert_allclose(change["frequency_Hz"], np.sqrt([4, 8]) / (2 * np.pi))
    np.testing.assert_allclose(change["same_index_overlap_squared"], [1, 1])
    np.testing.assert_allclose(change["tangent_over_K_in_reference_basis"], [0, 1 / 9])
    G[2, 1, 1] = 27.0
    shifted = _modes(M, K, G)["all_directions"]
    np.testing.assert_allclose(shifted["squared_omega_s2"], [-1, 4])
    assert shifted["frequency_Hz"][0] is None
    np.testing.assert_allclose(shifted["same_index_overlap_squared"], [0, 0])


def test_tip_operator_nonproportional_damping_and_opposing_loads():
    M = np.array([[2.0, 0.2], [0.2, 1.5]])
    K = np.array([[10.0, 2.4], [2.4, 14.0]])
    C = np.diag([0.1, 0.32])
    tip = np.array([0.2, 0.7])
    dt = 0.007
    t = np.arange(300) * dt
    a = np.column_stack((np.sin(10 * t), np.sin(18 * t)))
    v = _integral(a, dt)
    q = _integral(v, dt)
    F = a @ M.T + v @ C.T + q @ K.T
    loads = np.stack((1.5 * F, -0.5 * F), axis=2)
    terms = _tip_terms(M, C, K, dt, tip, loads)
    np.testing.assert_allclose(terms.sum(axis=1), q @ tip, atol=1e-13)
    stats = _stats(q @ tip, {"arm": terms[:, 0], "spatial": terms[:, 1]})
    assert stats["terms"]["arm"]["signed_projection"] == pytest.approx(1.5)
    assert stats["terms"]["spatial"]["signed_projection"] == pytest.approx(-0.5)
    assert _stats(0 * t, {"empty": t})["terms"]["empty"]["signed_projection"] is None
    loads[0, 0, 0] = 1
    with pytest.raises(ValueError, match="zero initial"):
        _tip_terms(M, C, K, dt, tip, loads)


def _archive(folder, motion):
    """Prescribe q, v and a. Manufacture compatible spatial forces algebraically."""
    cfg, spec = _spec(motion, count=1)
    c, mesh, _, _, _ = spec
    rotating = motion == "rotating"
    d = (RotatingBeam if rotating else BeamDynamics)(*spec)
    t = np.arange(c.steps + 1) * c.dt
    qa = np.column_stack((np.sin(11 * t), np.sin(13 * t))) * (1.2 if rotating else 1)
    qv = _integral(qa, c.dt)
    q = _integral(qv, c.dt)
    force = np.zeros((c.steps, *mesh.points.shape))
    acceleration = np.zeros_like(force)
    Q = np.zeros_like(q)
    for i in range(1, c.steps + 1):
        if rotating:
            M, bias = d.inertia(q[i], qv[i])
            J = d.jacobian(q[i])
            acceleration[i - 1] = d._state(q[i], qv[i], qa[i]).a
        else:
            M, bias, J = d.M, 0, d.phi
        Q[i] = M @ qa[i] + bias + d.K @ q[i] + d.C @ qv[i]
        A = J.reshape(2, -1)
        f = force[i - 1].ravel()
        f[::3] = 0.01
        f += A.T @ np.linalg.solve(A @ A.T, Q[i] - A @ f)
    folder.mkdir()
    save_json(folder / "case.json", cfg)
    save_json(folder / "status.json", dict(status="complete", samples=c.steps))
    save_json(
        folder / "metadata.json",
        dict(
            restart_step=0,
            mechanics="beam-rotating" if rotating else "beam",
            beam_motion=motion,
            beam_shapes=d.count,
            lattice_dt_s=c.dt,
            astra_sha256={"test": "manufactured"},
        ),
    )
    theta = q[1:] @ d.theta[-1]
    xi = 0.25 * d.beam.chord - d.beam.axis
    if rotating:
        z = np.array([d.axis_z(x)[-1] for x in q[1:]])
        z -= xi * np.cos(q[1:, : d.count] @ d.slope[-1]) * np.sin(theta)
    else:
        z = -q[1:] @ d.h[-1] - xi * theta
    hist = np.column_stack(
        (
            np.arange(1, len(t)),
            t[1:],
            force.sum(axis=1),
            np.rad2deg(theta),
            z,
            [d.max_rotation(x) for x in q[1:]],
            np.zeros((c.steps, 3)),
        )
    )
    np.savetxt(
        folder / "history.csv",
        hist,
        delimiter=",",
        comments="",
        header="step,time_s,drag_N,side_N,lift_N,twist_deg,tip_z_m,max_rotation_rad,inlet_m_s,gust_m_s,ratio",
    )
    # Keep one unsaved spatial step so that the full-clock force check
    # cannot be replaced by checking just the sampled spatial projections.
    steps = np.delete(np.arange(1, len(t)), 1)
    np.savez(
        folder / "coordinates.npz",
        step=steps,
        t=t,
        q=q,
        qv=qv,
        qa=qa,
        Q=Q,
        dry_M=d.dry_M,
        K=d.K,
        C=d.C,
        M_displaced=d.M_displaced,
        phi=d.phi,
    )
    np.savez(
        folder / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        step=steps,
        force=force[steps - 1],
        a=acceleration[steps - 1],
    )


def test_matched_record_and_corruption(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _archive(left, "linear")
    _archive(right, "rotating")
    report = compare(left, right)
    assert report["checks"]["peak_tip_reconstruction_error_rad"] < 1e-12
    assert report["checks"]["peak_shifted_tip_error_rad"] < 1e-12
    assert report["checks"]["peak_height_reconstruction_error_m"] < 1e-12
    assert report["checks"]["peak_shifted_height_error_m"] < 1e-12
    assert report["checks"]["peak_frame_inertia_error_Nm"] < 1e-12
    for interval in report["intervals"]:
        for field in ("tip_twist_deg", "shifted_tip_twist_deg", "tip_z_m", "shifted_tip_z_m"):
            terms = interval[field]["terms"]
            names = ("mean_axial", "mean_other", "remaining_load", "inertia")
            if field.endswith("_m"):
                names += ("tip_map",)
            assert sum(terms[k]["signed_projection"] for k in names) == pytest.approx(1.0)
        for field in ("first_bending_Nm", "first_torsion_Nm", "all_dual_sqrt_J"):
            terms = interval[field]["terms"]
            for keys in (
                ("arm", "spatial"),
                ("midpoint_arm", "midpoint_spatial"),
                ("arm_at_linear_load", "spatial_on_rotated"),
            ):
                total = sum(terms[k]["signed_projection"] for k in (*keys, "inertia"))
                assert total == pytest.approx(1.0)
    path = right / "coordinates.npz"
    with np.load(path) as data:
        saved = dict(data)
    tampered = dict(saved, Q=saved["Q"].copy())
    tampered["Q"][2, 0] += 0.03
    np.savez(path, **tampered)
    with pytest.raises(ValueError, match="fail equilibrium"):
        compare(left, right)
    np.savez(path, **saved)
    path = right / "fields.npz"
    with np.load(path) as data:
        saved = dict(data)
    saved["force"][2, -1, 2] += 0.02
    np.savez(path, **saved)
    with pytest.raises(ValueError, match="spatial resultant"):
        compare(left, right)
    saved["force"][2, 0, 2] -= 0.02
    np.savez(path, **saved)
    with pytest.raises(ValueError, match="rotating nodal loads"):
        compare(left, right)
    path = right / "metadata.json"
    save_json(path, dict(json.loads(path.read_text()), astra_sha256={"test": "different"}))
    with pytest.raises(ValueError, match="common ASTRA"):
        compare(left, right)
