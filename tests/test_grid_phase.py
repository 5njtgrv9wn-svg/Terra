"""Signs, SI resultants and reproducibility of the static height control."""

import hashlib

import numpy as np
import pytest

from terra.output import save_json
from tools import grid_phase as gp
from tools.grid_phase_modes import poles


def test_phase_matrix_and_resolved_section():
    main, edges, pilot = (gp.matrix(k) for k in ("main", "edges", "pilot"))
    assert [len(main), len(edges), len(pilot)] == [84, 32, 4]
    assert not main.keys() & edges.keys()
    assert all(c["steps"] == 512 for c in pilot.values())
    for config in {**main, **edges}.values():
        s = gp.section(config)
        n = s.cells_per_chord
        assert s.flow_options["shape"] == (6 * n + 1, 1, 3 * n)
        assert s.alpha_deg == 0 and s.gust_amplitude_m_s == 0
        assert s.steps * s.dt * s.speed_m_s / gp.CHORD == pytest.approx(24)
        assert s.ramp_steps * s.dt == pytest.approx(0.04)
    up = gp.section(main["phase-16-9-diffuse-up005"])
    down = gp.section(main["phase-16-9-diffuse-down005"])
    assert down.flow_options["origin"][2] - up.flow_options["origin"][2] == pytest.approx(
        0.01 * up.dx
    )
    np.testing.assert_array_equal(up.structural_geometry.points, down.structural_geometry.points)


@pytest.mark.parametrize(
    ("n", "initial", "gaps", "indices", "changes"),
    [
        (16, 22, [0.0101633248], [12], [1]),
        (24, 40, [0.0114325315], [20], [-1]),
        (32, 86, [0.0169453059, 0.0232966366], [18, 28], [-1, -1]),
    ],
)
def test_row_crossings_and_mirrors(n, initial, gaps, indices, changes):
    assert gp.occupied_sites(n, 0) == initial
    shifts = [0]
    records = {}
    found = gp.contact_lines(n)
    assert len(found) == len(gaps)
    for (d, i, s), gap, index, change in zip(found, gaps, indices, changes):
        assert d == pytest.approx(gap) and i == index and s == change
        for side in [-1, 1]:
            x = d + side * gp.HALF_WIDTH
            sites = gp.occupied_sites(n, x)
            assert sites == gp.occupied_sites(n, -x)
            records[x] = dict(
                solid_sites=sites, CL=0.1 * side, CM_ea=0.02, drift_CL=0.01 * side, drift_CM_ea=0
            )
            shifts.extend([x, -x])
    events = gp.crossings(n, records)
    assert [e["change_sites"] for e in events] == changes
    assert all(e["prior_change_CL"] == pytest.approx(0.18) for e in events)
    assert all(e["change_CM_quarter"] == pytest.approx(-0.03) for e in events)
    nsolid = np.array([gp.occupied_sites(n, x) * 2 * n for x in shifts])
    h = -np.array(shifts) * gp.CHORD / n
    assert gp.occupancy_check(n, h, np.zeros_like(h), nsolid)["mean_error_rows"] == 0


def test_projection_sign_normalization_and_heave_boundary_term():
    t = np.linspace(0.0, 1.0, 1001)
    theta = np.cos(2 * np.pi * t)
    dx = 0.002
    h = dx * np.sin(2 * np.pi * t)
    energy = 3 * np.ones_like(t)
    q_area = 5.0
    box = gp.sensitivity(h, theta, energy, t[1], dx, q_area)
    assert box["B_Js"] == pytest.approx(6.0)
    assert box["lift_factor"] == pytest.approx(0, abs=1e-14)
    assert box["moment_factor"] == pytest.approx(gp.CHORD * q_area * np.pi / 6, rel=1e-5)
    assert box["antisymmetric_factor"] == pytest.approx(box["moment_factor"])
    reverse = gp.sensitivity(h, -theta, energy, t[1], dx, q_area)
    assert reverse["moment_factor"] == pytest.approx(-box["moment_factor"])
    quarter = gp.sensitivity(h[:251], theta[:251], energy[:251], t[1], dx, q_area)
    assert quarter["lift_factor"] == pytest.approx(q_area * dx / 3)
    straight = gp.sensitivity(t, 2 * t, energy, t[1], dx, q_area)
    assert straight["antisymmetric_factor"] == pytest.approx(0)
    assert straight["moment_factor"] < 0
    with pytest.raises(ValueError, match="positive window energy"):
        gp.sensitivity(h, theta, energy * 0, t[1], dx, q_area)


def test_static_poles_and_nonsymmetric_coupling_signs():
    m = np.diag([2.0, 1.0])
    c = np.diag([0.4, 0.6])
    k = np.diag([10.0, 25.0])
    # Here the off-diagonal addition is triangular, so it has no effect
    # on the eigenvalues. A negative lift derivative increases stiffness.
    test = poles(m, c, k, 2, 1, -1, 1)
    np.testing.assert_allclose(test["low_mode_rates_per_s"], [-0.1, -0.3], atol=1e-13)
    np.testing.assert_allclose(test["low_mode_Hz"], np.sqrt([6 - 0.01, 25 - 0.09]) / (2 * np.pi))
    assert test["real_poles"] == 0 and test["max_rate_per_s"] < 0
    assert poles(m, c, k, 2, 1, 6, 0)["max_rate_per_s"] > 0
    # With positive cross inertia a positive pitch slope lowers the sum
    # of squared undamped frequencies by m12 * ΔK21 / det(M).
    m[0, 1] = m[1, 0] = 0.1
    test = poles(m, 0 * c, k, 2, 1, 0, 1)
    trace = sum((2 * np.pi * f) ** 2 for f in test["low_mode_Hz"])
    assert trace == pytest.approx((10 + 50 - 0.2) / 1.99)


def test_prefix_is_immutable_when_a_case_advances(tmp_path):
    text = b"step,time_s\n1,0.1\n2,0.2\n"
    path = tmp_path / "history.csv"
    path.write_bytes(text + b"3,")
    x, digest = gp.history(tmp_path, 2, 0.1, prefix=True)
    assert list(x["step"]) == [1, 2]
    assert digest == hashlib.sha256(text).hexdigest()
    with pytest.raises(ValueError):
        gp.history(tmp_path, 2, 0.1)
    path.write_bytes(text + b"4,0.3\n")
    with pytest.raises(ValueError, match="step indices"):
        gp.history(tmp_path, 3, 0.1)


def test_odd_lift_and_even_drag():
    x = np.array([0.3, -0.2, 0.1])
    y = np.array([-0.3, 0.2, 0.1])
    plus = dict(mean=x, std=abs(x) / 4, prior=x * 0.9, sites=None)
    minus = dict(mean=y, std=abs(y) / 5, prior=y * 0.9, sites=None)
    row = gp.pair(0.01, plus, minus)
    assert row["mirror_defect"] == 0
    assert (row["CL"], row["CM_ea"], row["CD"]) == tuple(x)
    assert row["drift_CM_ea"] == pytest.approx(-0.02)
    with pytest.raises(ValueError, match="occupancy"):
        gp.pair(0.01, plus, dict(minus, sites=10))


def test_fixed_control_checks_nodal_moment_and_source(tmp_path):
    cfg = gp.case(16, 6, "diffuse", 0.005)
    s = gp.section(cfg)
    step = np.arange(1, s.steps + 1)
    points = s.structural_geometry.points
    scale = 0.5 * s.rho_kg_m3 * s.speed_m_s**2 * s.chord_m * s.dx
    force = np.zeros((s.snapshots, len(points), 3))
    force[:, 0, :] = scale * np.array([0.1, 0.0, 0.3])
    cm = (0.1 * points[0, 2] - 0.3 * (points[0, 0] - 0.25 * gp.CHORD)) / gp.CHORD
    save_json(tmp_path / "case.json", cfg)
    save_json(tmp_path / "status.json", dict(samples=s.steps, status="complete"))
    save_json(
        tmp_path / "metadata.json",
        dict(
            periodic_span=True,
            astra=s.flow_options,
            reference_area_m2=s.chord_m * s.dx,
            source_sha256={"a": "a"},
            astra_sha256={"b": "b"},
        ),
    )
    save_json(
        tmp_path / "summary.json",
        dict(mean_CL=0.3, mean_CM=cm, mean_CD=0.1, max_lattice_mach=0.1, peak_density_departure=0),
    )
    columns = dict(
        step=step,
        time_s=step * s.dt,
        time_chords=step * s.dt * s.speed_m_s / s.chord_m,
        gust_m_s=0.0,
        inlet_m_s=6.0,
        drag_N=scale * 0.1,
        lift_N=scale * 0.3,
        CL=0.3,
        CD=0.1,
        CM=cm,
    )
    np.savetxt(
        tmp_path / "history.csv",
        np.column_stack(np.broadcast_arrays(*columns.values())),
        header=",".join(columns),
        comments="",
        delimiter=",",
    )
    ids = np.linspace(1, s.steps, s.snapshots, dtype=int)
    np.savez(tmp_path / "fields.npz", points=points, step=ids, force=force)
    row = gp.fixed_record(tmp_path, cfg, {})
    assert row["mean"][1] == pytest.approx(cm + 0.15 * 0.3)
    with pytest.raises(ValueError, match="inconsistent fixed solver"):
        gp.fixed_record(tmp_path, cfg, {"astra_sha256": {"b": "c"}})
    force[:, 1] = force[:, 0]
    force[:, 0] = 0.0
    np.savez(tmp_path / "fields.npz", points=points, step=ids, force=force)
    with pytest.raises(ValueError, match="nodal elastic-axis moment"):
        gp.fixed_record(tmp_path, cfg, {})
