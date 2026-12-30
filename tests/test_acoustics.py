import numpy as np
import pytest

from terra.acoustics import Duct
from terra.coupling import Controls, Coupled, Region
from terra.mesh import block
from terra.solid import Material, Newmark, Solid


def test_standing_wave():
    errors = []
    for n in (8, 16, 32):
        s = block((1.0, 1.0, 1.0), (1, 1, n)).surface("x+")
        z = (np.arange(n) + 0.5) / n
        d = Duct(
            s, dt=0.25 / n, length=1.0, area=1.5, cells=n, rho=2.0, speed=1.0, p0=np.cos(np.pi * z)
        )
        energy = d.energy()
        for _ in range(n):
            d.trial(s.reference, 0 * s.reference, s.area)
            d.commit()
        assert d.energy() == pytest.approx(energy, rel=1.0e-12)
        assert np.max(np.abs(d.velocity[[0, -1]])) == 0.0
        errors.append(
            np.linalg.norm(d.pressure - np.cos(np.pi * z) * np.cos(np.pi * 0.25)) / np.sqrt(n)
        )
    assert min(np.array(errors[:-1]) / errors[1:]) > 3.96


def test_two_fluids_and_one_solid_exact_energy():
    # One uniform cell on each side of an elastic block. With sealed ends
    # the two compressible columns act as springs. A common initial velocity
    # excites the symmetric translation, keeping the block undeformed.
    mesh = block((1.0, 1.0, 1.0), (1, 1, 1))
    fixed = np.ones_like(mesh.points, dtype=bool)
    fixed[:, 0] = False
    solid = Solid(mesh.points, mesh.cells, Material.isotropic(60.0, 0.3, 3.0), fixed)
    dt = 0.0025
    dyn = Newmark(solid, dt)
    state = dyn.initial(v=np.broadcast_to([0.01, 0.0, 0.0], mesh.points.shape))
    regions = []
    for name in ("x-", "x+"):
        s = mesh.surface(name)
        d = Duct(s, dt=dt, length=1.0, area=1.0, cells=1, rho=1.0, speed=3.0)
        regions.append(Region(name, d, s))
    system = Coupled(
        dyn,
        state,
        regions,
        controls=Controls(
            rtol=1e-9, displacement_atol=1e-14, velocity_atol=1e-12, force_atol=1e-12
        ),
    )
    e0 = sum(dyn.energy(state))
    for i in range(120):
        out = system.advance()
        E = sum(dyn.energy(out.state)) + sum(r.flow.energy() for r in regions)
        assert abs(E / e0 - 1.0) < 2.0e-9
        # Exact discrete trapezoidal oscillator. omega² = (9+9)/3
        w = np.sqrt(6.0)
        phase = (i + 1) * 2 * np.arctan(w * dt / 2)
        np.testing.assert_allclose(out.state.u[:, 0], 0.01 * np.sin(phase) / w, atol=2.0e-11)
        assert regions[0].flow.pressure[0] == pytest.approx(-regions[1].flow.pressure[0], abs=2e-12)


def test_boundary_power_and_dissipation():
    surface = block((1.0, 1.0, 1.0), (1, 1, 6)).surface("x-")
    flow = Duct(
        surface,
        dt=0.01,
        length=1.0,
        area=1.5,
        cells=6,
        rho=2.0,
        speed=1.0,
        drag=2.0,
        inlet=0.05,
        outlet=0.0,
    )
    for _ in range(20):
        flow.trial(surface.reference, 0 * surface.reference, surface.area)
        flow.commit()
        assert abs(flow.balance["defect_J"]) < 1.0e-17
    assert flow.balance["drag_J"] > 0
    assert flow.balance["ends_J"] > 0


def test_small_acoustic_volume_change_far_from_the_coordinate_origin():
    mesh = block((1.0, 1.0, 1.0), (1, 1, 1), origin=(1.0e6, 0.0, 0.0))
    surface = mesh.surface("x+")
    flow = Duct(surface, dt=1.0e-6, length=1.0, area=1.0, cells=1, rho=1000.0, speed=1500.0)
    d = np.array([[2.0e-13, 0.0, 0.0]])
    # Adding this increment to the absolute coordinates would erase it.
    np.testing.assert_array_equal(surface.reference + d, surface.reference)
    force = flow.trial_displacement(d, 0 * d, surface.area)
    flow.commit()
    assert flow.pressure[0] == pytest.approx(1000.0 * 1500.0**2 * 2.0e-13, rel=1.0e-14)
    assert force[0, 0] == -flow.pressure[0]
