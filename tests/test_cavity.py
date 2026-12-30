"""3-D potential flow, signs and work, dry/wet support, reversible coupling."""

import numpy as np
import pytest

from terra.cavity import Cavity, wet_surface
from terra.coupling import Controls, ConvergenceError
from terra.interface import Interface
from terra.mesh import block, boundary_faces
from tools.cavity import box, breathing, coupled, cylinder, piston_system, pulse


def test_closed_3d_mode_consistent_mass_and_trapezoidal_dispersion():
    coarse, fine = box(1), box(2)
    assert coarse["continuum_pressure_error_Pa"] / fine["continuum_pressure_error_Pa"] > 3.9
    for result in (coarse, fine):
        assert result["discrete_pressure_error_Pa"] < 1e-10
        assert result["discrete_velocity_error_m_s"] < 1e-16
        assert result["relative_energy_drift"] < 1e-12


@pytest.mark.parametrize("piston", [True, False])
def test_traveling_wave_work_and_swept_volume(piston):
    a, b = (pulse(n, piston=piston) for n in (32, 64))
    for key in ("relative_pressure_L2", "relative_velocity_L2", "relative_wave_energy_error"):
        assert a[key] / b[key] > 3.7
        assert b[key] < 0.014
    assert b["transverse_velocity_m_s"] < 1e-13
    assert b["relative_work_defect"] < 1e-11
    assert b["volume_defect_m3"] < 1e-17
    assert b["volume_change_m3"] == pytest.approx(-1.35e-5 if piston else 0.0, abs=1e-16)


def test_clamped_slab_against_monolithic_mixed_pressure_velocity_column():
    result = coupled()
    assert 2 <= result["max_iterations"] < 10
    assert result["pressure_error_Pa"] < 1e-10
    assert result["fluid_velocity_error_m_s"] < 1e-12
    assert result["displacement_error_m"] < 1e-13
    assert result["speed_error_m_s"] < 1e-12
    assert result["relative_energy_drift"] < 1e-10


def test_rigid_bore_bessel_modes_and_degenerate_azimuthal_subspace():
    coarse, fine = cylinder(8), cylinder(16)
    for mode in ("radial", "azimuthal"):
        assert coarse[mode]["relative_error"] / fine[mode]["relative_error"] > 3.8
        assert fine[mode]["relative_error"] < 0.05
        assert fine[mode]["min_shape_assurance"] > 0.999
    a, b = fine["azimuthal"]["eigen_Hz"]
    assert a == pytest.approx(b, rel=1e-11)


def test_compliant_bore_matches_analytic_root_and_discrete_monolithic_mode():
    coarse, fine = breathing(8, 24), breathing(16, 48)
    assert fine["continuum_Hz"] == pytest.approx(33591.736262, rel=1e-8)
    assert coarse["spatial_error"] / fine["spatial_error"] > 3.7
    assert fine["spatial_error"] < 0.022
    for result in (coarse, fine):
        assert result["pressure_shape_assurance"] > 0.99
        assert result["coupling_frequency_error"] < 1e-9
        assert result["peak_normalized_pressure_error"] < 1e-8
        assert result["peak_normalized_displacement_error"] < 1e-8
        assert result["relative_energy_drift"] < 1e-9


def test_failed_coupling_discards_pending_fluid_and_keeps_history():
    system, _, _ = piston_system()
    system.advance()
    flow = system.regions[0].flow
    old = (flow.pressure, flow.potential, flow.forces(), flow.velocity)
    scalar = (flow.energy(), flow.volume_change, flow.balance.copy())
    system.controls = Controls(max_iter=2, rtol=1e-11)
    with pytest.raises(ConvergenceError):
        system.advance()
    assert flow.step == system.step == 1
    assert (flow.energy(), flow.volume_change, flow.balance) == scalar
    for value, previous in zip((flow.pressure, flow.potential, flow.forces(), flow.velocity), old):
        np.testing.assert_array_equal(value, previous)
    with pytest.raises(RuntimeError, match="candidate"):
        flow.commit()


def test_warped_closed_cavity_translation_added_mass_and_local_pressure_transfer():
    mesh = block((1, 1, 1), (3, 2, 2))
    a, b, c = 0.24, -0.15, 0.18

    def map_points(x, y, z):
        return np.stack([x + a * y * z, y + b * z * x, z + c * x * y], axis=-1)

    xyz = map_points(*mesh.points.T)
    # Integrate the known polynomial map separately from the Hex8 quadrature.
    s, w = np.polynomial.legendre.leggauss(5)
    x, y, z = np.meshgrid(*([(s + 1) / 2] * 3), indexing="ij")
    jac = 1 - a * b * z**2 - b * c * x**2 - c * a * y**2 + 2 * a * b * c * x * y * z
    weight = np.einsum("i,j,k->ijk", w, w, w) * jac / 8
    points = map_points(x, y, z)
    volume = weight.sum()
    centroid = np.sum(points * weight[..., None], axis=(0, 1, 2)) / volume
    u = np.array([0.002, 0.003, -0.004])
    acc = np.array([0.3, -0.6, 0.1])
    rho, speed, dt = 970.0, 1450.0, 1.0e-4
    p = 200.0 - rho * (xyz @ acc)
    compression = np.sum(weight * (200.0 - rho * (points @ acc)) ** 2) / (2 * rho * speed**2)
    surface = wet_surface(xyz, boundary_faces(mesh.cells)[:, ::-1])
    flow = Cavity(xyz, mesh.cells, surface, dt=dt, speed=speed, rho=rho, p0=p, phi0=xyz @ u)
    assert flow.volume == pytest.approx(volume, rel=1e-13)
    resultant = -rho * volume * acc
    np.testing.assert_allclose(flow.forces().sum(axis=0), resultant, atol=1e-10)
    moment = np.cross(xyz, surface.distribute(flow.forces())).sum(axis=0)
    np.testing.assert_allclose(moment, np.cross(centroid, resultant), atol=1e-10)
    np.testing.assert_allclose(
        surface.distribute(flow.forces()),
        surface.pressure(200.0 - rho * (surface.reference @ acc)),
        atol=1e-11,
    )
    for k in range(1, 6):
        t = dt * k
        d = np.broadcast_to(t * (u + t * acc / 2), surface.reference.shape)
        v = np.broadcast_to(u + t * acc, surface.reference.shape)
        f = flow.trial_displacement(d, v, surface.area)
        flow.commit()
        np.testing.assert_allclose(flow.pressure, p, rtol=0, atol=3e-10)
        np.testing.assert_allclose(flow.velocity - (u + t * acc), 0.0, atol=2e-15)
        np.testing.assert_allclose(f.sum(axis=0), resultant, rtol=0, atol=3e-10)
        assert flow.balance["compression_J"] == pytest.approx(compression, rel=1e-12)
        assert flow.balance["kinetic_J"] == pytest.approx(
            0.5 * rho * volume * np.sum((u + t * acc) ** 2), rel=1e-12
        )
        assert abs(flow.volume_change) < 1e-19
        assert abs(flow.balance["defect_J"]) < 1e-14


def test_pressure_ends_share_rim_with_moving_walls_and_supply_axial_inertia():
    mesh = block((0.5, 0.3, 0.4), (4, 2, 2))
    faces = np.vstack([mesh.patches[axis] for axis in ("y-", "y+", "z-", "z+")])[:, ::-1]
    wall = wet_surface(mesh.points, faces)
    rho, dt = 1000.0, 5e-5
    u = np.array([0.001, -0.002, 0.003])
    acc = np.array([0.4, -0.2, 0.3])
    p = 550 - rho * (mesh.points @ acc)
    ports = [(ids, p[ids]) for ids in (mesh.nodes("x-"), mesh.nodes("x+"))]
    flow = Cavity(
        mesh.points,
        mesh.cells,
        wall,
        dt=dt,
        rho=rho,
        speed=1500.0,
        wet_faces=faces,
        p0=p,
        phi0=mesh.points @ u,
        pressure_bc=ports,
    )
    for k in range(1, 5):
        t = k * dt
        d = np.broadcast_to(t * (u + t * acc / 2), wall.reference.shape)
        v = np.broadcast_to(u + t * acc, wall.reference.shape)
        flow.trial_displacement(d, v, wall.area)
        flow.commit()
        work = dt * rho * 0.5 * 0.3 * 0.4 * acc * (u + (t - dt / 2) * acc)
        np.testing.assert_allclose(flow.pressure, p, rtol=0, atol=1e-9)
        assert flow.balance["wall_J"] == pytest.approx(work[1:].sum(), rel=1e-11, abs=1e-17)
        assert flow.balance["ends_J"] == pytest.approx(work[0], rel=1e-11, abs=1e-17)
        assert abs(flow.balance["end_outflow_m3"]) < 1e-19
        assert abs(flow.balance["defect_J"]) < 1e-16


def test_warped_face_load_with_distinct_node_ids_against_direct_gauss_integral():
    mesh = block((1.0, 0.6, 0.8), (1, 1, 1))
    points = mesh.points.copy()
    points[-1] += [0.06, -0.10, 0.11]
    quad = mesh.patches["z+"][:, ::-1]
    wall = wet_surface(points, quad)
    rng = np.random.default_rng(23)
    order = rng.permutation(len(points))
    p = rng.normal(size=len(points))
    flow = Cavity(
        points[order],
        np.argsort(order)[mesh.cells],
        wall,
        rho=1,
        speed=20,
        dt=0.001,
        p0=p[order],
    )
    corner = quad[0]
    xyz = points[corner]
    expected = np.zeros_like(points)
    xi, w = np.polynomial.legendre.leggauss(5)
    for a, wa in zip((xi + 1) / 2, w / 2):
        for b, wb in zip((xi + 1) / 2, w / 2):
            shape = np.array([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b])
            da = (1 - b) * (xyz[1] - xyz[0]) + b * (xyz[2] - xyz[3])
            db = (1 - a) * (xyz[3] - xyz[0]) + a * (xyz[2] - xyz[1])
            expected[corner] -= wa * wb * (shape @ p[corner]) * shape[:, None] * np.cross(da, db)
    np.testing.assert_allclose(wall.distribute(flow.forces()), expected, atol=1e-15, rtol=1e-13)
    motion = rng.normal(size=points.shape)
    virtual_work = p[order] @ (flow.B @ (wall.H @ motion).ravel())
    assert virtual_work == pytest.approx(np.sum(motion * expected), abs=1e-15)


def test_prescribed_pressure_on_every_node_uses_constrained_reactions():
    grid = block((2.0, 0.3, 0.1), (1, 1, 1))
    ports = [(grid.nodes(end), lambda t: 50.0 * t) for end in ("x-", "x+")]
    f = Cavity(grid.points, grid.cells, rho=2, speed=10, dt=0.001, pressure_bc=ports)
    f.trial()
    f.commit()
    v = 2.0 * 0.3 * 0.1
    np.testing.assert_array_equal(f.pressure, 0.05)
    np.testing.assert_array_equal(f.velocity, 0)
    assert f.balance["end_outflow_m3"] == pytest.approx(-v * 0.05 / f.bulk, rel=1e-13)
    assert f.balance["ends_J"] == pytest.approx(v * 0.05**2 / (2 * f.bulk), rel=1e-13)
    assert abs(f.balance["defect_J"]) < 1e-20


def test_subcoordinate_wall_increment_and_uniform_pressure_mode():
    mesh = block((1, 0.3, 0.2), (4, 1, 1), origin=(1e6, 0.0, 0.0))
    wall = wet_surface(mesh.points, mesh.patches["x-"][:, ::-1])
    flow = Cavity(mesh.points, mesh.cells, wall, rho=1000.0, speed=1500.0, dt=1e-5)
    d = np.zeros_like(wall.reference)
    d[:, 0] = 2e-13
    np.testing.assert_array_equal(wall.reference + d, wall.reference)
    f = flow.trial_displacement(d, d / flow.dt, wall.area)
    assert f[:, 0].sum() < 0
    flow.commit()
    mean_p = (flow.M @ flow.pressure).sum() / flow.volume
    assert mean_p == pytest.approx(flow.bulk * 2e-13, rel=1e-12)
    assert flow.volume_change == pytest.approx(-0.3 * 0.2 * 2e-13, rel=1e-12)
    assert abs(flow.balance["mass_defect_m3"]) < 1e-26


def test_precompressed_initial_state_is_stationary_under_held_displacement():
    mesh = block((2, 0.5, 0.4), (4, 1, 1))
    wall = wet_surface(mesh.points, mesh.patches["x-"][:, ::-1])
    d = np.zeros_like(wall.reference)
    d[:, 0] = 1.0e-5
    p0 = 1000 * 1500**2 * 1.0e-5 / 2
    f = Cavity(mesh.points, mesh.cells, wall, rho=1000, speed=1500, dt=1e-4, p0=p0, d0=d)
    f.trial_displacement(d, 0 * d, wall.area)
    f.commit()
    assert f.balance["change_J"] == f.balance["wall_J"] == 0
    np.testing.assert_array_equal(f.pressure, p0)
    assert f.volume_change == pytest.approx(-2e-6)
    np.testing.assert_allclose(f.forces().sum(axis=0), [-0.2 * p0, 0, 0], atol=1e-12)


def test_two_closed_components_keep_independent_uniform_pressures():
    mesh = block((1, 1, 1), (1, 1, 1))
    pts = np.vstack([mesh.points, mesh.points + [3, 0, 0]])
    cells = np.vstack([mesh.cells, mesh.cells + 8])
    p = np.repeat([14.0, -10.0], 8)
    flow = Cavity(pts, cells, rho=990, speed=1440, dt=0.001, p0=p, phi0=5 * p)
    flow.trial()
    flow.commit()
    np.testing.assert_array_equal(flow.pressure, p)
    np.testing.assert_array_equal(flow.potential, 0)
    np.testing.assert_array_equal(flow.velocity, 0)
    assert flow.balance["defect_J"] == 0


@pytest.mark.parametrize("shape", [(2, 2, 1), (2, 2, 2)])
def test_edge_and_corner_contacts_require_distinct_fluid_nodes(shape):
    mesh = block((0.02, 0.02, 0.01), shape)
    pair = mesh.cells[[0, -1]]
    nodes = np.unique(pair)
    with pytest.raises(ValueError, match="distinct fluid node IDs"):
        Cavity(mesh.points[nodes], np.searchsorted(nodes, pair), dt=1e-5, rho=1000, speed=100)


def test_edge_pinch_cannot_short_circuit_an_existing_fluid_path():
    # A continuous outer ring surrounds two diagonal obstacles. Fluid on
    # opposite sides of their shared edge must travel around the obstacles.
    mesh = block((0.04, 0.04, 0.01), (4, 4, 1))
    cells = np.delete(mesh.cells, [6, 9], axis=0)
    with pytest.raises(ValueError, match="non-manifold fluid boundary"):
        Cavity(mesh.points, cells, dt=1e-5, rho=1000, speed=100)


@pytest.mark.parametrize("shape", [(2, 2, 1), (2, 2, 2), (2, 1, 1)])
def test_sealed_contact_does_not_transmit_a_pressure_wave(shape):
    # Coincident coordinates along an edge, corner or partition. The two
    # distinct node sets make an explicit wall correspondence necessary.
    mesh = block((0.02, 0.02, 0.01), shape)
    points = mesh.points[mesh.cells[[0, -1]]].reshape(-1, 3)
    cells = np.arange(16).reshape(2, 8)
    wet = boundary_faces(cells)[:, ::-1]
    wall = wet_surface(points, wet)
    p0 = np.r_[np.arange(8), np.zeros(8)]
    flow = Cavity(points, cells, wall, wet_faces=wet, dt=1e-5, rho=1000, speed=100, p0=p0)
    for _ in range(3):
        flow.trial(wall.reference, np.zeros_like(wall.reference), wall.area)
        flow.commit()
    assert np.max(abs(flow.pressure[:8] - p0[:8])) > 0.01
    np.testing.assert_array_equal(flow.pressure[8:], 0.0)
    np.testing.assert_array_equal(flow.velocity[1], 0.0)


def test_shared_face_transmits_pressure():
    mesh = block((0.02, 0.01, 0.01), (2, 1, 1))
    p0 = np.zeros(len(mesh.points))
    p0[mesh.nodes("x-")] = 1
    flow = Cavity(mesh.points, mesh.cells, dt=1e-5, rho=1000, speed=100, p0=p0)
    flow.trial()
    flow.commit()
    assert np.max(abs(flow.pressure[mesh.nodes("x+")])) > 1e-6


def test_trial_replacement_and_failed_inlet_are_reversible():
    mesh = block((1, 1, 1), (2, 1, 1))
    wall = wet_surface(mesh.points, mesh.patches["x+"][:, ::-1])
    values = [1.0, 2.0, 3.0]
    flow = Cavity(
        mesh.points,
        mesh.cells,
        wall,
        rho=2.0,
        speed=3.0,
        dt=0.01,
        pressure_bc=[(mesh.nodes("x-"), lambda t: values[round(t / 0.01)])],
    )
    zeros = np.zeros_like(wall.reference)
    f = flow.trial(wall.reference, zeros, wall.area)
    flow.trial(wall.reference + 0.001, zeros, wall.area)
    np.testing.assert_array_equal(flow.trial(wall.reference, zeros, wall.area), f)
    flow.rollback()
    assert flow.step == 0
    assert flow.balance == {}
    with pytest.raises(RuntimeError, match="candidate"):
        flow.commit()
    flow.trial(wall.reference, zeros, wall.area)
    values[1] = np.nan
    with pytest.raises(ValueError, match="pressure boundary"):
        flow.trial(wall.reference, zeros, wall.area)
    with pytest.raises(RuntimeError, match="candidate"):
        flow.commit()
    np.testing.assert_array_equal(flow.pressure[mesh.nodes("x-")], 1.0)


def test_geometry_orientation_ports_and_quadrature_are_checked():
    mesh = block((1, 1, 1), (2, 2, 2))
    face = mesh.patches["x-"][:, ::-1]
    wall = wet_surface(mesh.points, face)
    kw = dict(dt=0.01, rho=10.0, speed=15.0)
    with pytest.raises(ValueError, match="Jacobian"):
        Cavity(mesh.points * [-1, 1, 1], mesh.cells, **kw)
    with pytest.raises(ValueError, match="duplicate"):
        Cavity(mesh.points, np.vstack([mesh.cells, mesh.cells[0]]), **kw)
    with pytest.raises(ValueError, match="facing into"):
        Cavity(mesh.points, mesh.cells, wet_surface(mesh.points, face[:, ::-1]), **kw)
    with pytest.raises(ValueError, match="coincide"):
        Cavity(mesh.points, mesh.cells, wall, wet_faces=face[:, ::-1], **kw)
    with pytest.raises(ValueError, match="wet_surface"):
        Cavity(mesh.points, mesh.cells, Interface(mesh.points, face, subdivision=(2, 2)), **kw)
    with pytest.raises(ValueError, match="pressure"):
        Cavity(mesh.points, mesh.cells, wall, pressure_bc=[(mesh.nodes("x-"), 5)], **kw)
    with pytest.raises(ValueError, match="pressure"):
        Cavity(mesh.points, mesh.cells, pressure_bc=[([0], 0), ([0], 1)], **kw)
    flow = Cavity(mesh.points, mesh.cells, wall, pressure_bc=[(mesh.nodes("x+"), None)], **kw)
    d = np.zeros_like(wall.reference)
    d[:, 0] = 1.1
    with pytest.raises(ValueError, match="volume"):
        flow.trial_displacement(d, d, wall.area)
