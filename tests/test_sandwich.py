import numpy as np
import pytest

from terra.sandwich import Layer, exact, sandwich


def test_phasor_constraints_and_transmission():
    c = Layer()
    h = c.thickness_m
    z = np.linspace(0, h, 4097)
    xi = np.linspace(0, c.depth_m, 4097)
    wall, t, u, v = exact(c, z, xi)
    np.testing.assert_allclose(u[[0, -1]], wall, rtol=1e-14)
    np.testing.assert_allclose(v[0], 1j * c.omega * wall)
    np.testing.assert_allclose(v[-1], [0.0, c.driver_m_s])
    du = np.gradient(u, z, edge_order=2)
    g = c.shear_Pa * (1.0 + 1j * c.omega * c.damping_s)
    np.testing.assert_allclose(g * np.array([-du[0], du[-1]]), t, rtol=1e-6)
    visc = [m.rho_kg_m3 * m.nu_m2_s for m in [c.inside, c.outside]]
    np.testing.assert_allclose(visc * np.gradient(v, xi, axis=0, edge_order=2)[0], t, rtol=1e-6)
    with pytest.raises(ValueError):
        Layer(n=6)
    with pytest.raises(ValueError):
        Layer(inside=dict(rho_kg_m3=-1.0, nu_m2_s=0.01))


@pytest.mark.astra
def test_independent_fluid_regions():
    pytest.importorskip("astra_les")
    s = sandwich(8, 6)
    assert s["max_ratio"] <= 1.0
    assert s["wall_nonuniformity_m"] < 1.0e-10
    assert s["mirror_mismatch_m_s"] < 1.0e-10
    assert s["max_energy_defect_J"] < 1.0e-15
    assert s["inside"]["amplitude_m"] > 0
    assert s["outside"]["amplitude_m"] > 0
    assert s["solid_error"] < 0.4
