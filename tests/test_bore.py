"""The liquid in a pipe has its own mesh and transverse inertia."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.bore import dimensions, fill_bore
from terra.cavity import Cavity, wet_surface
from terra.cli import execute
from terra.crossflow import Crossflow, _without_gas, prepare
from terra.mesh import tube
from terra.study import estimate


def settings():
    cfg = json.loads((Path(__file__).parents[1] / "cases" / "crossflow-3d.json").read_text())
    cfg.update(
        shape=[1, 16, 4], cells_per_diameter=8, threads=1, snapshots=3, steps=100, ramp_steps=50
    )
    cfg["bore"]["inlet"].update(start_s=0.0, duration_s=0.00012)
    return cfg


@pytest.mark.parametrize("nt,nr", [(8, 1), (16, 3), (24, 4), (32, 3)])
def test_wetted_faces_and_weights(nt, nr):
    m = tube(0.008, 0.010, 0.08, [1, nt, 4])
    b = fill_bore(m, nr)
    assert dimensions(nt, 4, nr) == (nr, len(b.points), len(b.cells))
    np.testing.assert_array_equal(b.points[b.ring], m.points[m.indices[0, :-1]])
    s = wet_surface(m.points, m.patches["bore"])
    d = Cavity(b.points, b.cells, s, dt=2e-6, rho=1000, speed=1480)
    assert d.volume == pytest.approx(0.08 * 0.008**2 * nt / 2 * np.sin(2 * np.pi / nt), rel=1e-12)
    assert (d.volumes > 0).all() and (b.average > 0).all()
    x, y, z = b.points.T
    np.testing.assert_allclose(
        b.sample(2 + 11 * x + 13 * y + 17 * z), [2 + 17 * 0.04, 0.016 * 11, 0.016 * 13], atol=1e-13
    )
    with pytest.raises(ValueError, match="multiple"):
        dimensions(12, 4, 1)
    with pytest.raises(ValueError, match="positive"):
        dimensions(8, 4, False)


@pytest.mark.parametrize("nz", [2, 3, 4, 5, 12])
def test_same_midpoint_on_staggered_grids(nz):
    from terra.crossflow import midpoint_pressure

    m = tube(0.008, 0.010, 0.08, [1, 16, nz])
    b = fill_bore(m)
    x, y, z = b.points.T
    p_fem = 15 + 77 * x - 33 * y + 1.28e5 * z
    p_duct = 15 + 1.28e5 * (np.arange(nz) + 0.5) * 0.08 / nz
    target = 15 + 1.28e5 * 0.04
    assert midpoint_pressure(p_duct) == pytest.approx(target, abs=1e-9)
    assert midpoint_pressure(p_fem, b) == pytest.approx(target, abs=1e-9)


def test_transverse_inertia_from_pressure():
    mesh = tube(0.008, 0.010, 0.08, [1, 16, 6])
    b = fill_bore(mesh)
    s = wet_surface(mesh.points, mesh.patches["bore"])
    acc = np.array([1.5, -0.35, 0.0])
    rho, dt = 1000.0, 7.5e-6
    p = -rho * (b.points @ acc)
    flow = Cavity(b.points, b.cells, s, dt=dt, rho=rho, speed=1480, p0=p)
    for i in range(1, 9):
        t = i * dt
        wall = s.wall(
            np.broadcast_to(0.5 * t * t * acc, mesh.points.shape),
            np.broadcast_to(t * acc, mesh.points.shape),
        )
        f = flow.trial_displacement(
            s.H @ np.broadcast_to(0.5 * t * t * acc, mesh.points.shape), wall.velocity, wall.area
        )
        np.testing.assert_allclose(f.sum(axis=0), -acc * flow.volume * rho, atol=2e-13)
        flow.commit()
        np.testing.assert_allclose(flow.pressure, p, atol=3e-10)
        np.testing.assert_allclose(
            flow.velocity, np.broadcast_to(t * acc, flow.velocity.shape), atol=1e-14
        )
        assert abs(flow.balance["defect_J"]) < 1e-21


def test_clamped_shell_mass():
    cfg = settings()
    cfg.pop("kind")
    c = Crossflow(**cfg)
    mesh, solid, fluid, _, line = prepare(c)
    assert line == pytest.approx(-c.rho_kg_m3 * c.outer_m**2 * 8 * np.sin(np.pi / 8))
    mass = solid.mass + line * c.length_m
    assert mass > 0
    for i in range(3):
        v = np.zeros_like(mesh.points)
        v[:, i] = 1.0
        assert v.ravel() @ (solid.M @ v.ravel()) == pytest.approx(mass if i < 2 else solid.mass)
    assert fluid.volume * fluid.rho > solid.mass
    with pytest.raises(ValueError, match="excessive"):
        _without_gas(solid, mesh, c.length_m, 3 * solid.mass / c.length_m)
    with pytest.raises(ValueError, match="duct"):
        Crossflow(**dict(cfg, bore=dict(cfg["bore"], drag_per_s=0.5)))


@pytest.mark.astra
def test_three_dimensional_bore(tmp_path):
    pytest.importorskip("astra_les")
    cfg = settings()
    out = tmp_path / "pipe"
    score = execute(cfg, out)
    est = estimate(cfg, pilot=out)
    assert score["peak_axial_probe_Pa"] > 1000
    assert score["peak_diametral_x_Pa"] > 1e-3
    assert score["peak_crossflow_m"] > 0
    assert score["max_ratio"] <= 1
    assert score["max_bore_mass_defect_m3"] < 1e-16
    assert score["max_energy_defect_J"] < 1e-9
    assert "fluid_velocity_m_s" in (out / "bore.vtu").read_text()
    from terra.viewer import model

    cuts = model(out)["flow"]["fields"][-2:]
    assert [f["axes"] for f in cuts] == [["x", "y"], ["z", "x"]]
    assert cuts[1]["values"]["shape"] == [3, 32]
    with np.load(out / "fields.npz") as a:
        assert a["bore_pressure"].shape == (3, est["fluid_nodes"])
        assert a["bore_velocity"].shape == (3, est["fluid_cells"], 3)
        assert a["bore_velocity"].nbytes + a["bore_pressure"].nbytes == est["bore_snapshot_bytes"]
        d = np.genfromtxt(out / "history.csv", names=True, delimiter=",")
        assert score["peak_midpoint_pressure_Pa"] == abs(d["midpoint_p_Pa"]).max()
        np.testing.assert_array_equal(d["midpoint_p_Pa"], d["inside_p_Pa"])
        center = a["bore_stations"][2]
        assert d["inside_p_Pa"][-1] == pytest.approx(
            a["bore_weights"] @ a["bore_pressure"][-1, center]
        )
    with pytest.raises(ValueError, match="matching"):
        estimate(dict(cfg, bore=dict(cfg["bore"], model="duct")), pilot=out)
