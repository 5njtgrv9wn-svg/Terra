"""Independent pole-pair recovery, ambiguous matching and input checks."""

import json

import numpy as np
import pytest

from terra.beam_wing import _stations, beam_case
from terra.output import save_json
from tools.beam_clock import inputs as clock_input
from tools.beam_grid import inputs as grid_input
from tools.beam_study import case
from tools.beam_tracking import (
    _checks,
    _grid_match,
    _shape,
    audit,
    follow,
    grid_audit,
    identify,
    mac,
    neutral_reference,
    plot,
    station,
)


def test_modal_assurance_is_phase_scale_and_coordinate_invariant():
    a = np.array([1.2, 0.1 + 2j, 0.7j])
    b = np.array([1.4j, 0.6j, 0.4])
    mass = np.array([[4.0, 0.3, 0], [0.3, 1.7, 0.1], [0, 0.1, 1.0]])
    change = np.array([[1.2, 2.1, 0.0], [0.0, 1.0, 0.7], [0.2, 0.0, 3.0]])
    score = mac(a, b, mass)
    assert 0 < score < 1
    assert mac(a * (3 - 4j), b / 20, mass) == pytest.approx(score)
    assert mac(
        np.linalg.solve(change, a), np.linalg.solve(change, b), change.T @ mass @ change
    ) == pytest.approx(score)
    assert mac(a, 3j * a, mass) == pytest.approx(1.0)
    assert mac([1, 1j], [1, -1j], np.eye(2)) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="nonzero"):
        mac(a, a * 0, mass)
    with pytest.raises(ValueError, match="incompatible"):
        mac(a[1:], b, mass)


def test_pencil_recovers_complex_shapes_growth_and_native_equilibrium():
    # Simultaneous decaying and growing components, a trend and a third
    # coordinate used in the full fit but absent from the pole estimator.
    t = np.arange(2500) / 2000
    tau = t - t.mean()
    poles = np.array([0.23 + 2j * np.pi * 7.3, -0.86 + 2j * np.pi * 12.25])
    A = np.array([[1 + 0.25j, 0.15 - 0.4j, -0.1j], [0.17j, 0.9, 0.08 + 0.04j]])
    Z = np.exp(np.outer(tau, poles))
    omega = 2 * np.pi * np.array([3.6, 12.1, 21.2])
    modes = np.diag([0.2, 1.0, 2.0])
    mass = np.linalg.inv(modes @ modes.T)
    damping = np.diag([0.2, 0.5, 0.1])
    h = t[1] - t[0]
    lag = np.exp(poles * h)
    D = 2 * (lag - 1) / (h * (lag + 1))
    vel = np.array([0.25, -0.1, 0.3])
    x = (Z @ A).real + tau[:, None] * vel + 0.2
    v = ((Z * D) @ A).real + vel
    a = ((Z * D**2) @ A).real
    f = a + v @ damping + x * omega**2
    fit = identify(t, x, v, f, modes, omega, damping, np.eye(3)[0], np.eye(3)[1], (6,))[6]
    # Add a known out-of-balance aerodynamic damping load. The displacement
    # pole is untouched but the work diagnostic must detect the bad phase.
    shifted = identify(t, x, v, f - v, modes, omega, damping, np.eye(3)[0], np.eye(3)[1], (6,))[6]
    assert len(fit["poles"]) == 2
    for key in ("residual_M", "residual_K", "residual_velocity_M", "residual_load_Kinv"):
        assert fit[key] < 1e-9
    for k, p in enumerate(fit["poles"]):
        s = p["growth_per_s"] + 2j * np.pi * p["frequency_Hz"]
        assert s == pytest.approx(poles[k], abs=1e-9)
        np.testing.assert_allclose(_shape(p), modes @ A[k], rtol=1e-9, atol=1e-10)
        assert mac(_shape(p), modes @ A[k], mass) == pytest.approx(1)
        assert p["single_residual_M"] > 0.25
        assert p["velocity_mismatch_M"] < 1e-9
        assert p["force_mismatch_Kinv"] < 1e-9
        assert p["work_rate_per_s"] == pytest.approx(D[k].real, abs=1e-9)
        assert abs(p["work_defect_per_s"]) < 1e-9
        kinetic = np.linalg.norm(D[k] * A[k]) ** 2
        total = kinetic + np.linalg.norm(omega * A[k]) ** 2
        defect = shifted["poles"][k]["work_defect_per_s"]
        assert defect == pytest.approx(-kinetic / total, abs=1e-9)
        np.testing.assert_allclose(
            p["dry_mass_fraction"], abs(A[k]) ** 2 / np.linalg.norm(A[k]) ** 2
        )
    assert shifted["poles"][0]["growth_per_s"] > 0 > shifted["poles"][0]["work_rate_per_s"]
    record = dict(t=t, q=x, qv=v, qa=a, Q=f, dry_M=np.eye(3), K=np.diag(omega**2), C=damping)
    assert max(_checks(record).values()) < 1e-9
    with pytest.raises(ValueError, match="endpoint"):
        _checks(dict(record, Q=-f))


def pole(shape, f, twist, motion):
    q = np.asarray(shape)
    return dict(
        q_real=q.real, q_imag=q.imag, frequency_Hz=f, strength_twist=twist, strength_M=motion
    )


def test_follow_ignores_frequency_and_amplitude_swaps_across_explicit_gap():
    a, b = np.array([1, -1j]), np.array([1, 1j])
    stations = {
        100: dict(poles=[pole(a, 9, 1, 1), pole(b, 11, 0.1, 0.1)]),
        90: dict(poles=[pole(b, 9.1, 1, 1), pole(-3j * a, 11, 0.3, 0.2)]),
        80: dict(poles=[pole(a, 11.2, 1, 0.3), pole(b, 8.9, 0.3, 1)]),
    }
    links = follow(stations, np.eye(2), np.eye(2), speeds=[80, 90, 95, 100])
    assert links[90]["index"] == 1
    assert links[90]["closest_frequency"] == links[90]["twist_leader"] == 0
    assert links[90]["reciprocal"]
    assert links[90]["MAC_M"] == pytest.approx(1.0)
    assert links[90]["next_best_MAC"] == pytest.approx(0.0)
    assert links[90]["skipped_percent"] == [95]
    assert links[80]["index"] == 0
    assert links[80]["mass_leader"] == 1
    assert links[80]["anchor_MAC_M"] == pytest.approx(1.0)
    assert not links[80]["skipped_percent"]


def test_tied_shapes_halt_continuation_and_nonreciprocal_match_is_visible():
    a, b = pole([1, 0], 9, 1, 1), pole([0, 1], 10, 0.5, 1)
    stations = {
        100: dict(poles=[a, b]),
        90: dict(poles=[a, pole([1j, 0], 10, 0.1, 0.1)]),
        80: dict(poles=[a]),
    }
    links = follow(stations, np.eye(2), np.eye(2), speeds=[80, 90, 100])
    assert links[90]["index"] is None
    assert 80 not in links
    stations[90]["poles"] = [b]
    links = follow(stations, np.eye(2), np.eye(2), speeds=[80, 90, 100])
    assert not links[90]["reciprocal"]
    assert links[90]["index"] is None
    assert 80 not in links
    assert links[90]["MAC_M"] == pytest.approx(0)
    assert links[90]["reverse_next_best_MAC"] == pytest.approx(0)
    assert not follow(stations, np.eye(2), np.eye(2), speeds=[90, 100, 110])


def test_reject_unmatched_artifacts_and_partial_anchor(tmp_path):
    folder = tmp_path / "cantilever-sharp-100-16-small"
    folder.mkdir()
    (folder / "status.json").write_text(json.dumps(dict(status="running")))
    with pytest.raises(ValueError, match="running"):
        audit(tmp_path, partial=True)
    (folder / "case.json").write_text(json.dumps({"kind": "wing"}))
    with pytest.raises(ValueError, match="centred sharp"):
        station(folder, 100)
    with pytest.raises(ValueError, match="complete tracks"):
        plot(
            dict(
                kind="sharp-beam-tracking",
                inputs={"100": {}},
                sweeps=[dict(nominal=True, stations={})],
            ),
            tmp_path / "chart.png",
        )


def test_optional_neutral_shape_only_hashes_reference_and_verifies_force(tmp_path):
    cfg = case("sharp", 100, 16, "small")
    cfg.pop("kind")
    c, beam, count, _ = beam_case(cfg)
    strips = beam.strips(count, c.rho_kg_m3)
    M, K = strips.dry_M, strips.K
    speed = 26.0
    frequency = 7.0
    dt = c.chord_m / (12 * speed)
    q = np.array([0.2j, 0, 0, 0, 1, 0, 0, 0])
    d = 2j * np.tan(np.pi * frequency * dt) / dt
    force = (K + d**2 * M) @ q
    reference = dict(
        speed_m_s=speed,
        frequency_Hz=frequency,
        q_real=q.real.tolist(),
        q_imag=q.imag.tolist(),
        Q_real=force.real.tolist(),
        Q_imag=force.imag.tolist(),
    )
    archive = tmp_path / "orbit.json"
    archive.write_text(json.dumps({"reference": reference}))
    first = neutral_reference(archive, M, K)
    assert sum(first["dry_mass_fraction"]) == pytest.approx(1.0)
    assert sum(first["dry_stiffness_fraction"]) == pytest.approx(1.0)
    archive.write_text(
        json.dumps({"extra": 24, "reference": dict(reference, note="more cases")}, indent=2)
    )
    assert neutral_reference(archive, M, K)["reference_sha256"] == first["reference_sha256"]
    reference["Q_real"] = (-force.real).tolist()
    archive.write_text(json.dumps({"reference": reference}))
    with pytest.raises(ValueError, match="inconsistent"):
        neutral_reference(archive, M, K)


def _short(wall, percent, level, control):
    # Keep the beam with its real M, K and all eight channels. Shorten the
    # algebraic fixture's clock to 2400 increments at 16 sites per chord.
    return dict(
        case(wall, percent, level, control),
        speed_m_s=1.8288,
        steps=150 * level,
        ramp_steps=4 * level,
    )


def _release(root, cfg, growth=0.18):
    root.mkdir()
    save_json(root / "case.json", cfg)
    args = cfg.copy()
    args.pop("kind")
    c, b, count, damping = beam_case(args)
    dry = b.strips(count, c.rho_kg_m3, damping)
    t = np.arange(c.steps + 1) * c.dt
    # Three acceleration tones start from rest. Two discrete antiderivatives
    # give the same poles plus a linear trend in displacement.
    shapes = np.zeros((3, 8))
    shapes[0, [0, 4]] = 0.02, 0.15
    shapes[1, [0, 5]] = 0.002, 0.0003
    shapes[2, [1, 6]] = -0.006, 0.0007
    s = np.array([growth, -0.9, -0.6]) + 2j * np.pi * np.array([9.2, 4.8, 20.3])
    a = np.exp(np.outer(t, s)).imag @ shapes

    def integral(values):
        inc = 0.5 * c.dt * (values[1:] + values[:-1])
        return np.vstack((np.zeros(8), np.cumsum(inc, axis=0)))

    v = integral(a)
    q = integral(v)
    force = a @ dry.dry_M + q @ dry.K
    np.savez(
        root / "coordinates.npz",
        t=t,
        q=q,
        qv=v,
        qa=a,
        Q=force,
        dry_M=dry.dry_M,
        K=dry.K,
        C=dry.C,
        M_displaced=np.zeros_like(dry.K),
    )
    save_json(root / "status.json", dict(status="complete", samples=c.steps))
    astra = {"flow.cpp": "shared"}
    if "fine_box" in cfg:
        astra["refined_les.py"] = "driver"
    save_json(
        root / "metadata.json",
        dict(
            restart_step=0,
            mechanics="beam",
            beam_shapes=count,
            lattice_dt_s=c.dt,
            source_sha256={"beam_wing.py": "same"},
            astra_sha256=astra,
            astra={"fine_box": cfg.get("fine_box")},
        ),
    )
    down, theta, _, bend, rate = _stations(np.array([0.0, b.span]), b, count)
    z, pitch = -q[1:] @ down[1], q[1:] @ theta[1]
    h = dict(
        step=np.arange(1, c.steps + 1),
        time_s=t[1:],
        ratio=np.zeros(c.steps),
        iterations=np.full(c.steps, 2),
        tip_axis_z_m=z,
        tip_z_m=z - (0.25 * b.chord - b.axis) * pitch,
        twist_deg=np.degrees(pitch),
        clamp_flexure_Nm=b.EI * (q[1:, :count] @ bend[0]),
        clamp_torsion_Nm=b.GJ * (q[1:, count:] @ rate[0]),
        max_rotation_rad=abs(pitch),
        CL=np.zeros(c.steps),
        CD=np.zeros(c.steps),
        upstream_z_m_s=np.zeros(c.steps),
    )
    save_json(root / "summary.json", dict(max_rotation_rad=max(abs(pitch))))

    def write():
        np.savetxt(
            root / "history.csv",
            np.column_stack(list(h.values())),
            delimiter=",",
            header=",".join(h),
            comments="",
        )

    write()
    return h, write


def test_read_manufactured_release_and_reject_mislabeled_history(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.beam_tracking.case", _short)
    root = tmp_path / "cantilever-sharp-100-16-small"
    h, write = _release(root, _short("sharp", 100, 16, "small"))
    report = audit(tmp_path, partial=True)
    assert report["inputs"][91]["status"] == "absent"
    station8 = next(
        w["stations"][100]
        for w in report["sweeps"]
        if w["rank"] == 8 and w["requested_start_s"] == 0.55 and w["requested_end_s"] == 1.5
    )
    p = station8["poles"][station8["match"]["index"]]
    assert p["frequency_Hz"] == pytest.approx(9.2, abs=1e-8)
    assert p["growth_per_s"] == pytest.approx(0.18, abs=1e-8)
    assert abs(p["work_defect_per_s"]) < 1e-8
    assert report["inputs"][100]["four_channel"]["match"]["MAC_M"] > 0.9999999
    h["clamp_flexure_Nm"][149] *= -1
    write()
    with pytest.raises(ValueError, match="root flexure"):
        station(root, 100)


def test_grid_work_and_matching_use_distinct_native_clocks(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.beam_tracking.case", _short)
    monkeypatch.setattr("tools.beam_grid.case", _short)
    for level, speed, variant in [
        (16, 100, "uniform"),
        (16, 90, "uniform"),
        (24, 90, "uniform"),
        (16, 90, "box"),
        (24, 90, "box"),
    ]:
        key, _, cfg = grid_input(level, speed, variant)
        _release(tmp_path / key, cfg, growth=-0.22 if level == 24 else 0.18)
    track = tmp_path / "track.json"
    source = audit(tmp_path, partial=True)
    save_json(track, source)
    report = grid_audit(tmp_path, track, boxes=(16, 24))
    assert report["inputs"]["U24"]["dt_s"] * 1.5 == pytest.approx(report["inputs"]["U16"]["dt_s"])
    assert len(report["pairs"]) == 6
    assert report["pairs"]["B16->B24"]["growth_sign_changes"] == 18
    assert report["pairs"]["U24->B24"]["growth_sign_changes"] == 0
    link = report["pairs"]["U16->U24"]
    assert link["matched"] == link["growth_sign_changes"] == link["work_sign_changes"] == 18
    r = next(a for a in report["sweeps"] if a["rank"] == 8)
    g = r["pairs"]["U16->U24"]
    assert g["MAC_M"] > 0.999999
    assert g["delta_growth_per_s"] == pytest.approx(-0.4, abs=1e-7)
    assert abs(r["pairs"]["U16->B16"]["delta_growth_per_s"]) < 1e-10
    # Assign a known intermediate pole to the 16/c geometry at the 24/c clock.
    key, _, cfg = clock_input("u16-24")
    _release(tmp_path / key, cfg, growth=0.08)
    timing = grid_audit(tmp_path, track, clocks=("u16-24",))
    assert timing["clock_codes"] == {"U16": "u16-16", "U16-24": "u16-24", "U24": "u24-24"}
    assert timing["pairs"]["U16->U16-24"]["same_grid"]
    assert not timing["pairs"]["U16->U16-24"]["same_clock"]
    assert timing["pairs"]["U16-24->U24"]["same_clock"]
    assert not timing["pairs"]["U16-24->U24"]["same_grid"]
    assert timing["inputs"]["U16"]["sha256"] == report["inputs"]["U16"]["sha256"]
    assert timing["inputs"]["U24"]["sha256"] == report["inputs"]["U24"]["sha256"]
    changes = next(s for s in timing["sweeps"] if s["rank"] == 8)["pairs"]
    growth = {"U16": 0.18, "U16-24": 0.08, "U24": -0.22}
    # Work per twice the energy gives Re(D). Its difference from the fitted
    # exponential rate is resolvable at the fixture's deliberately large dt.
    work = {}
    for name, rate in growth.items():
        dt = timing["inputs"][name]["dt_s"]
        z = np.exp((rate + 2j * np.pi * 9.2) * dt)
        work[name] = (2 * (z - 1) / ((z + 1) * dt)).real
    for label, record in changes.items():
        a, b = label.split("->")
        assert record["delta_growth_per_s"] == pytest.approx(growth[b] - growth[a], abs=1e-7)
        assert record["delta_work_per_s"] == pytest.approx(work[b] - work[a], abs=1e-7)
    with pytest.raises(ValueError, match="separate"):
        grid_audit(tmp_path, track, boxes=(16,), clocks=("u16-24",))
    with pytest.raises(ValueError, match="distinct"):
        grid_audit(tmp_path, track, clocks=("u16-16",))
    save_json(tmp_path / key / "case.json", dict(cfg, lattice_speed=0.06))
    with pytest.raises(ValueError, match="unexpected grid"):
        grid_audit(tmp_path, track, clocks=("u16-24",))
    source["inputs"][90]["sha256"]["coordinates.npz"] = "different"
    save_json(track, source)
    with pytest.raises(ValueError, match="files differ"):
        grid_audit(tmp_path, track)
    with pytest.raises(ValueError, match="duplicate"):
        grid_audit(tmp_path, track, boxes=(16, 16))


def test_cross_grid_reciprocal_matches_can_be_nontransitive():
    def p(b):
        return dict(pole([1, b], 8, 1, 1), growth_per_s=0.1, work_rate_per_s=0.1)

    rows = {
        "U16": dict(poles=[p(0)]),
        "U24": dict(poles=[p(0.5)]),
        "B24": dict(poles=[p(-0.5), p(0.9)]),
    }
    anchor = dict(match=dict(index=0, reciprocal=True, mass_scores=[1.0]), poles=[p(0)])
    links = _grid_match(rows, list(rows), np.eye(2), np.eye(2), anchor)
    assert links["U16->U24"]["consistent"] and links["U16->B24"]["consistent"]
    assert links["U24->B24"]["reciprocal"]
    assert not links["U24->B24"]["consistent"]
    assert "delta_growth_per_s" not in links["U24->B24"]
    with pytest.raises(ValueError, match="poles disagree"):
        _grid_match(rows, list(rows), np.eye(2), np.eye(2), dict(anchor, match=dict(index=1)))
