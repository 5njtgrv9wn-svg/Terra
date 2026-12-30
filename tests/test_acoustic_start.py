"""Initial wall phase, independent pressure data and exact restart of a sealed piston."""

import numpy as np
import pytest

from terra.acoustics import Duct
from terra.cavity import Cavity, wet_surface
from terra.coupling import Controls, Coupled, Region
from terra.mesh import block
from terra.solid import Material, Newmark, Solid


@pytest.fixture(params=[Duct, Cavity], ids=["duct", "cavity"])
def piston(request):
    mesh = block((1, 1, 1), (1, 1, 2))
    wall = wet_surface(mesh.points, mesh.patches["x+"])
    fixed = np.ones_like(mesh.points, dtype=bool)
    fixed[mesh.nodes("x+"), 0] = False
    solid = Solid(mesh.points, mesh.cells, Material.isotropic(250, 0, 1), fixed)
    dyn = Newmark(solid, 0.002)

    def fluid(d0=None):
        options = dict(dt=dyn.dt, rho=1, speed=np.sqrt(250), p0=1, d0=d0)
        if request.param is Duct:
            return Duct(wall, length=1, area=1, cells=2, **options)
        liquid = block((1, 1, 1), (1, 1, 2), origin=(1, 0, 0))
        return Cavity(liquid.points, liquid.cells, wall, **options)

    return dyn, wall, fluid


def test_precompressed_static_equilibrium_has_no_starting_pulse(piston):
    # A = L = 1, E = B = 250 Pa. A 2 N load compresses the fluid by
    # 1/250, giving 1 N pressure reaction plus 1 N elastic resistance.
    dyn, wall, make = piston
    external = wall.pressure(-2)
    u0 = dyn.solid.static(wall.pressure(-1))
    d0 = wall.H @ u0
    np.testing.assert_allclose(d0[:, 0], 1 / 250)
    fluid = make(d0)
    d0.fill(0)  # the fluid owns its integrated initial sweep
    force = external + wall.distribute(fluid.forces())
    state = dyn.initial(u=u0, force=force)
    region = Region("inside", fluid, wall)
    for d in (None, -wall.H @ u0):
        with pytest.raises(ValueError, match="initial wall displacement.*inside.*d0"):
            Coupled(dyn, state, [Region("inside", make(d), wall)])
    system = Coupled(dyn, state, [region])
    for _ in range(3):
        out = system.advance(external)
        np.testing.assert_allclose(out.state.v, 0, atol=2e-16)
        np.testing.assert_allclose(out.state.u, u0, atol=2e-16)
        np.testing.assert_allclose(fluid.pressure, 1, atol=2e-13, rtol=0)
        assert np.sum(fluid.volume_change) == pytest.approx(-1 / 250)
        assert abs(fluid.balance["wall_J"]) < 1e-16


def test_initial_pressure_can_drive_an_undeformed_wall(piston):
    dyn, wall, make = piston
    fluid = make()
    initial = dyn.initial(force=wall.distribute(fluid.forces()))
    system = Coupled(dyn, initial, [Region("inside", fluid, wall)])
    out = system.advance()
    assert np.max((wall.H @ out.state.u)[:, 0]) < 0
    assert np.sum(fluid.volume_change) > 0
    assert np.mean(fluid.pressure) < 1


def test_zero_total_sweep_does_not_mask_local_phase_error(piston):
    dyn, wall, make = piston
    fluid = make()
    system = Coupled(dyn, dyn.initial(), [Region("inside", fluid, wall)])
    u = np.zeros_like(wall.points)
    u[:, 0] = wall.points[:, 0] * (wall.points[:, 2] - 0.5) * 1e-4
    assert abs(np.sum(wall.area * (wall.H @ u)[:, 0])) < 1e-19
    # Replacing the initial state after construction must also be checked.
    system.state = dyn.initial(u=u)
    with pytest.raises(ValueError, match="initial wall displacement"):
        system.advance()
    assert fluid.step == system.step == 0
    d = wall.H @ u
    d[:, 1] = 1e-3  # tangential slip does not affect either model
    Coupled(dyn, system.state, [Region("inside", make(d), wall)])


def test_invalid_initial_wall_displacement(piston):
    _, wall, make = piston
    for d in (np.zeros(3), wall.reference * np.nan, 2.0 * wall.normal):
        with pytest.raises(ValueError, match="wall .*"):
            make(d)


@pytest.mark.parametrize("piston", [Cavity], indirect=True)
def test_restart_uses_actual_accepted_wall_iterate(piston):
    dyn, wall, make = piston
    fluid = make()
    old = dyn.initial(force=wall.distribute(fluid.forces()))
    # Fixed relaxation avoids solving this single uniform mode exactly.
    opts = dict(controls=Controls(rtol=1e-4, omega=0.5, omega_min=0.5, omega_max=0.5))
    system = Coupled(dyn, old, [Region("inside", fluid, wall)], **opts)
    first = system.advance()
    checkpoint = fluid.checkpoint()
    mismatch = fluid.B @ (wall.H @ first.state.u).ravel() - checkpoint["swept"]
    assert np.max(abs(mismatch)) > np.finfo(float).eps
    other = make()
    other.restore(**checkpoint)
    resumed = Coupled(dyn, first.state, [Region("inside", other, wall)], step=1, **opts)
    expected, actual = system.advance(), resumed.advance()
    assert expected.history == actual.history
    np.testing.assert_array_equal(actual.state.u, expected.state.u)
    np.testing.assert_array_equal(other.pressure, fluid.pressure)
