"""Independent archive checks and a direct periodic pressure projection."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.plunge import Plunge
from terra.plunge_response import driven
from tools.plunge_audit import (
    _check_comparison,
    _compact,
    _driven_mechanics,
    _work,
    base_response,
    check_fields,
    marker_forces,
    section_report,
    span_lift,
)
from tools.plunge_inertia import mobility, roma, symbol
from tools.plunge_plot import matrix, protocol


def test_matched_protocol_and_nondimensional_rigid_control():
    rows = []
    cases = Path(__file__).resolve().parents[1] / "cases"
    for label, steps in protocol():
        stem = label
        if label == "pulse-12":
            stem = "pulse"
        elif label == "pulse" and steps == 720:
            stem = "pulse-fine"
        if steps == 360:
            stem += "-360"
        case = json.loads((cases / ("plunge-" + stem + ".json")).read_text())
        assert case.pop("kind") == "plunge"
        rows.append(
            dict(case=case, signals=dict(cycles=[None] * 10), astra_sha256={"flow": "same"})
        )
    selected = matrix(rows)
    assert len(selected) == 11
    for n in (360, 720):
        c = Plunge(**selected["wing-grip", n]["case"])
        steel = Plunge(**selected["rigid", n]["case"])
        assert c.plate.free_m == pytest.approx(0.144)
        assert c.plate.EI_Nm2 / (c.lift_unit_N * c.plate.free_m**2) == pytest.approx(3.4)
        assert c.reference_speed_m_s * c.dt == pytest.approx(steel.reference_speed_m_s * steel.dt)
        assert c.flow_options["nu"] * c.dt == pytest.approx(steel.flow_options["nu"] * steel.dt)
        for i in (1, 37, c.steps - 67, c.steps):
            a, b = c.motion(i * c.dt), steel.motion(i * steel.dt)
            assert a.z == pytest.approx(b.z)
            assert a.v * c.dt == pytest.approx(b.v * steel.dt)
            assert a.a * c.dt**2 == pytest.approx(b.a * steel.dt**2)
    with pytest.raises(ValueError, match="duplicate"):
        matrix(rows + [rows[-1]])
    with pytest.raises(ValueError, match="missing"):
        matrix(rows[:-1])
    rows[-1]["astra_sha256"]["flow"] = "changed"
    with pytest.raises(ValueError, match="same recorded ASTRA"):
        matrix(rows)
    rows[-1]["astra_sha256"]["flow"] = "same"
    rows[-1]["case"]["cs"] = 0.1
    with pytest.raises(ValueError, match="match"):
        matrix(rows)


def test_roma_moments_and_incompressible_mobility():
    # The odd mesh has no Nyquist mode. Apply a direct velocity projection
    # on all volume sites independently of the compressed surface operator.
    shape = (9, 7, 11)
    xyz = np.array([[2.4, 2.5, 4.1], [3.0, 3.0, 6.2], [4.25, 4.4, 4.5]])
    nodes, J = roma(xyz, np.zeros(3), 1.0, shape)
    np.testing.assert_allclose(J @ np.ones(J.shape[1]), 1.0)
    np.testing.assert_allclose(J @ nodes, xyz)
    np.testing.assert_allclose(J.multiply(J).sum(axis=1), 1.0 / 8)
    m = J.shape[0]
    B = mobility(nodes, J, shape).reshape(3 * m, 3 * m)
    np.testing.assert_allclose(B, B.T, atol=1.0e-15)
    assert np.linalg.eigvalsh(B).min() > 0
    values = np.array([-0.4, -0.2, 0.5])
    unit = np.array([0.6, 0.0, 0.8])
    v = unit[:, None] * values
    impulses = np.linalg.solve(B, v.ravel())
    spread = np.zeros((*shape, 3))
    spread[tuple(nodes.T)] = J.T @ impulses.reshape(3, m).T
    k = np.stack(np.meshgrid(*(np.fft.fftfreq(n) for n in shape), indexing="ij"), axis=3)
    k2 = (k * k).sum(3)
    k2[0, 0, 0] = 1.0
    hat = np.fft.fftn(spread, axes=(0, 1, 2))
    hat -= k * (((k * hat).sum(3) / k2)[..., None])
    np.testing.assert_allclose((k * hat).sum(3), 0, atol=2.0e-14)
    z = np.fft.ifftn(hat, axes=(0, 1, 2)).real
    np.testing.assert_allclose(J @ z[tuple(nodes.T)], v.T, atol=1.0e-14)
    mass = (z * z).sum()
    assert mass == pytest.approx(impulses @ v.ravel())
    normal_only = np.einsum("i,imjn,j->mn", unit, B.reshape(3, m, 3, m), unit)
    assert values @ np.linalg.solve(normal_only, values) < mass


def test_section_distinguishes_compression_and_local_variation():
    c = Plunge(condition="driven")
    change = np.array([[[0.04, 0.04]], [[0.002, 0]], [[0.001, 0.001]]])
    data = dict(
        step=np.array([1, 4, 5]),
        velocity=np.zeros((*change.shape, 3)),
        pressure=change * c.rho_kg_m3 / 3 * (c.dx / c.dt) ** 2,
        nu_sgs=np.ones_like(change) * 2 * c.flow_options["nu"],
    )
    data["velocity"][1, 0, 0, 0] = -0.5 * c.reference_speed_m_s
    comparison = dict(windows=dict(all=dict(first_s=3.0, last_s=4.0)))
    out = section_report(c, dict(time_s=np.arange(5)), data, comparison)
    assert out["whole"]["peak_relative_density"] == pytest.approx(0.04)
    w = out["fit_window"]
    assert w["peak_relative_density"] == pytest.approx(0.002)
    assert w["peak_plane_mean_density_shift"] == pytest.approx(0.001)
    assert w["peak_centered_relative_density"] == pytest.approx(0.001)
    assert w["negative_outlet_fraction"] == 0.25
    assert w["min_outlet_ux_U"] == -0.5
    assert w["peak_sgs_ratio"] == 2.0


def test_strip_loads_recover_signed_reactions_and_remove_phase_bias():
    c = Plunge(condition="driven", wall_cells=(6, 10), cells_per_chord=6)
    wall = c.dynamics().surface
    rng = np.random.default_rng(413)
    steps = np.arange(1, 60)
    # Uneven phase sampling leaks the first and third harmonics into a simple mean.
    phase = np.sort(rng.uniform(0, 2 * np.pi, len(steps)))
    time = phase / (2 * np.pi * c.motion.frequency_Hz)
    nx, ny = c.wall_cells
    mean = np.linspace(-0.2, 1.1, ny)
    lift = mean + (np.sin(phase) + 0.7 * np.cos(3 * phase))[:, None]
    cell = rng.uniform(-0.005, 0.005, (len(steps), nx, ny, 3))
    cell[..., 2] = lift[:, None, :] * c.lift_unit_N / (nx * ny)
    nodes = np.stack([wall.distribute(f.reshape(-1, 3)) for f in cell])
    recovered = marker_forces(c, nodes)
    np.testing.assert_allclose(recovered, cell, atol=1.0e-16)
    h = dict(time_s=time, CL=lift.mean(axis=1))
    row = dict(first_s=time[0], last_s=time[-1], mean_CL=mean.mean())
    result = span_lift(c, h, steps, recovered, dict(windows={"all": row}))
    est = result["all"]["by_harmonic_order"]
    assert abs(est["0"]["difference_from_history"]) > 1.0e-3
    for order in ("3", "5"):
        np.testing.assert_allclose(est[order]["strip_CL"], mean, atol=1.0e-13)
        assert abs(est[order]["difference_from_history"]) < 1.0e-13
    nodes[2, -1, 2] += 1.0e-5
    with pytest.raises(ValueError, match="marker transfer"):
        marker_forces(c, nodes)


def test_alternating_strip_load_is_visible_at_edges_even_when_total_vanishes():
    c = Plunge(condition="driven", wall_cells=(6, 10), cells_per_chord=6)
    nx, ny = c.wall_cells
    forces = np.zeros((nx, ny, 3))
    forces[..., 2] = (-1.0) ** np.arange(ny)
    nodes = c.dynamics().surface.distribute(forces.reshape(-1, 3))
    traction = nodes.reshape(nx + 1, ny + 1, 3)
    assert np.all(traction[:, 1:-1] == 0)
    assert np.all(nodes.sum(axis=0) == 0)
    assert np.any(traction[:, 0] != 0)
    np.testing.assert_array_equal(marker_forces(c, nodes[None])[0], forces)


def test_reject_changed_reference_or_secondary_station():
    fit = dict(reference=dict(gain=1.02), windows={"all": dict(near_tip=dict(lag_deg=4.2))})
    saved = json.loads(json.dumps(fit))
    _check_comparison(fit, saved)
    saved["windows"]["all"]["near_tip"]["lag_deg"] -= 0.01
    with pytest.raises(ValueError, match="near_tip lag"):
        _check_comparison(fit, saved)
    saved["reference"]["gain"] += 0.001
    with pytest.raises(ValueError, match="reference gain"):
        _check_comparison(fit, saved)


def test_even_grid_has_real_orthogonal_pressure_projection():
    shape = (8, 6, 12)
    P = np.array([[symbol(shape, i, j) for j in range(3)] for i in range(3)])
    P = np.moveaxis(P, (0, 1), (-2, -1))
    np.testing.assert_allclose(P @ P, P, atol=1.0e-15)
    for i in range(3):
        for j in range(3):
            p = P[..., i, j]
            u = np.fft.irfftn(p, s=shape, axes=(0, 1, 2))
            np.testing.assert_allclose(np.fft.rfftn(u), p, atol=1.0e-15)


@pytest.mark.parametrize("rigid", [False, True])
def test_frame_reconstruction_and_corruption(rigid):
    c = Plunge(steps=3, snapshots=3, rigid=rigid, wall_cells=(6, 10), cells_per_chord=6)
    d = c.dynamics()
    s = d.initial()
    states = []
    rng = np.random.default_rng(4)
    for _ in range(c.steps):
        s = d.trial(s, rng.normal(size=d.points.shape) * 1.0e-4)
        states.append(s)
    nx, _, nz = c.flow_options["shape"]
    data = dict(
        points=d.points,
        faces=d.faces,
        step=np.arange(1, 4),
        u=np.stack([s.u for s in states]),
        v=np.stack([s.v for s in states]),
        force=np.stack([s.force for s in states]),
        elastic_J=np.stack([d.elastic_by_cell(s) for s in states]),
        velocity=np.zeros((3, nx, nz, 3)),
        **{k: np.zeros((3, nx, nz)) for k in ("pressure", "vorticity_y", "nu_sgs")},
    )
    h = {}
    for k, a in [("root_z_m", "z"), ("root_velocity_m_s", "v"), ("root_acceleration_m_s2", "a")]:
        h[k] = np.array([getattr(s.base, a) for s in states])
    for i, k in enumerate(("drag_N", "side_N", "lift_N")):
        h[k] = data["force"][:, :, i].sum(axis=1)
    h["kinetic_J"], h["elastic_J"] = np.array([d.energy(s) for s in states]).T
    h["root_force_N"] = np.array([s.root_N for s in states])
    chord = (d.phi[-1] - d.phi[d.cells[1]]) / c.plate.chord_m
    h["tip_twist_deg"] = np.degrees(np.arctan([chord @ s.q for s in states]))
    h["max_slope"] = np.array([np.hypot(d.slope_x @ s.q, d.slope_y @ s.q).max() for s in states])
    h["coupling_power_gap_W"] = np.array([0.0, -1.0e-7, 2.0e-7])
    h["ib_body_J"] = c.dt * (
        (data["force"] * data["v"]).sum(axis=(1, 2)) - h["coupling_power_gap_W"]
    )
    h["relative_tip_m"] = data["u"][:, 3 * 11 + 10, 2] - h["root_z_m"]
    near = d.plate.shapes([0.05], [0.95 * 0.15], d.count)[0]
    h["near_z_m"] = np.array([near @ s.q * d.normal[2] + s.base.z for s in states])
    out = check_fields(c, h, data)
    assert out["frames"] == 3
    assert out["max_reaction_difference_N"] < 1.0e-12
    data["elastic_J"][1, :2] += [1.0e-9, -1.0e-9]
    with pytest.raises(ValueError, match="local elastic"):
        check_fields(c, h, data)
    data["elastic_J"][1, :2] -= [1.0e-9, -1.0e-9]
    data["u"][1, 0, 2] += 0.001
    with pytest.raises(ValueError, match="modal root"):
        check_fields(c, h, data)
    data["u"][1, 0, 2] -= 0.001
    h["root_force_N"][2] *= 1.1
    with pytest.raises(ValueError, match="reaction"):
        check_fields(c, h, data)


@pytest.mark.parametrize("damping", [0.0, 0.012])
def test_base_partition_matches_direct_newmark(damping):
    c = Plunge(
        condition="driven",
        cells_per_chord=6,
        wall_cells=(6, 10),
        steps_per_chord=180,
        steps=1200,
        damping_ratio=damping,
    )
    d = c.dynamics()
    s = d.initial()
    force = np.zeros_like(s.u)
    relative, accel = [], []
    for _ in range(c.steps):
        s = d.trial(s, force)
        relative.append(s.u[3 * 11 + 10, 2] - s.base.z)
        accel.append(s.base.a)
    np.testing.assert_allclose(base_response(c, accel), relative, atol=1.0e-14)


def test_phase_average_drops_ramp_and_preserves_clock():
    c = Plunge(condition="driven", steps=31200)
    t = np.arange(1, c.steps + 1) * c.dt
    phases = t * c.motion.frequency_Hz
    root = np.cos(2 * np.pi * phases) * 0.015
    z = 1.1 * 0.015 * np.cos(2 * np.pi * phases - 0.1) + 0.001
    h = dict(time_s=t, root_z_m=root, tip_z_m=z, relative_tip_m=z - root, CL=1.2 + root)
    for k in (
        "work_J",
        "loss_J",
        "base_quadrature_J",
        "ib_body_J",
        "coupling_power_gap_W",
        "ib_fluid_J",
    ):
        h[k] = np.zeros_like(t)
    h["root_work_J"] = np.ones_like(t) * 0.001
    h["CL"][phases < 2.9] = -14.0
    d = _compact(c, h, dict(windows=dict(all=dict(cycles=10))))
    assert len(d["cycles"]) == 10
    for row in d["cycles"]:
        assert row["lag_deg"] == pytest.approx(np.rad2deg(0.1))
        assert row["gain"] == pytest.approx(1.1)
        assert row["mean_CL"] == pytest.approx(1.2)
        assert row["work"]["root_work_J"] == pytest.approx(2.4)
    assert d["CL_mean"][0] == pytest.approx(1.215)
    assert d["root_z_m_std"].max() < 1.0e-12
    h["root_velocity_m_s"] = np.gradient(root, c.dt)
    h["root_acceleration_m_s2"] = np.gradient(h["root_velocity_m_s"], c.dt)
    h["root_force_N"] = np.zeros_like(t)
    keep = phases > 3.0
    window = driven(t[keep], root[keep], z[keep], c.motion.frequency_Hz)
    window.update(first_s=t[keep][0], last_s=t[-1])
    sample = np.array([110, 10000, 20000, 30000])
    cells = np.zeros((len(sample), 384))
    cells[0, 0] = 1.0
    cells[1:, 24 + 17] = 2.0
    blocks = _driven_mechanics(c, h, dict(windows=dict(all=window)), sample, cells)
    row = blocks["all"]
    assert row["energy_share"]["frames"] == 3
    assert row["energy_share"]["span_from_root"][17] == pytest.approx(1.0)
    assert row["energy_share"]["chord_from_leading_edge"][1] == pytest.approx(1.0)
    ratio = 1.0
    for k in ("base_inertia", "water_load"):
        ratio += row[k]["relative_real"] + 1j * row[k]["relative_imag"]
    assert ratio == pytest.approx(1.1 * np.exp(-0.1j))
    h["ib_fluid_J"][23] = 1.0e-6
    with pytest.raises(ValueError, match="positive energy"):
        _work(h, c.dt)
