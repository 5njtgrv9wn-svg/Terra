import json

import numpy as np
import pytest

from terra.flag import Flag, _comparison, body


def test_cylinder_attachment_and_plane_strain():
    c = Flag(body="linear", elements=(28, 4))
    mesh, solid, beam, cyl, area = body(c)
    root = mesh.points[mesh.nodes("x-")][:, [0, 2]]
    np.testing.assert_allclose(np.linalg.norm(root - 0.2, axis=1), 0.05, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(cyl[:, [0, 2]] - 0.2, axis=1), 0.05)
    assert area.sum() == pytest.approx(0.1 * (np.pi - np.arcsin(0.2)) * c.dx)
    assert np.max(abs(beam.reference[:, 1])) < 1.0e-15
    # A uniform external pressure leaves only the tip resultant on the beam.
    p = 100.0
    f = beam.pressure(p)
    np.testing.assert_allclose(f.sum(axis=0), [-p * 0.02 * c.dx, 0.0, 0.0], atol=1e-15)
    u = solid.static(f)
    assert u[mesh.nodes("x+"), 0].mean() < 0.0
    np.testing.assert_array_equal(u[:, 1], 0.0)
    np.testing.assert_allclose(u[mesh.indices[:, 0]], u[mesh.indices[:, 1]], atol=1e-13)


def test_settling_requires_range_and_wall_equilibrium():
    c = Flag()
    row = dict(
        drag_N_m=14.3,
        lift_N_m=0.76,
        flow_time_s=80.0,
        tip_x_m=22.7e-6,
        tip_z_m=820.0e-6,
        slip_rms_m_s=1e-5,
        internal_pressure_Pa=0.0,
        internal_pressure_range_Pa=0.0,
        equilibrium_defect_m=1.0e-7,
        flux_imbalance=0.001,
        mass_flux_imbalance=0.00001,
        density_departure=0.00099,
    )
    assert not _comparison(c, [row] * 3)["settled"]
    result = _comparison(c, [row] * 4)
    assert result["settled"]
    assert result["max_mass_flux_imbalance"] == row["mass_flux_imbalance"]
    assert result["max_density_departure"] == row["density_departure"]
    for changed in (
        dict(lift_N_m=0.8),
        dict(flux_imbalance=0.006),
        dict(equilibrium_defect_m=3e-6),
    ):
        assert not _comparison(c, [row] * 3 + [dict(row, **changed)])["settled"]
    with pytest.raises(ValueError):
        Flag(cells_per_diameter=14)


@pytest.mark.astra
def test_short_channel(tmp_path):
    pytest.importorskip("astra_les")
    from terra.cli import execute

    p = tmp_path / "channel"
    out = execute(
        dict(
            kind="flag",
            body="linear",
            elements=[24, 4],
            cells_per_diameter=10,
            ramp_s=0.04,
            spinup_s=0.04,
            block_s=0.02,
            blocks=4,
            threads=1,
        ),
        p,
    )
    assert not out["settled"]
    assert json.loads((p / "status.json").read_text())["samples"] == 4
    with np.load(p / "fields.npz") as f:
        assert f["velocity"].shape == (251, 41, 3)
        assert f["density"].shape == (251, 41)
        assert out["max_density_departure"] >= np.max(np.abs(f["density"] / 1000.0 - 1.0))
        assert f["u"][:, 1].max() == 0.0
        assert np.linalg.norm(f["force"]) > 0
