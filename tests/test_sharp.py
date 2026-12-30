"""Conservative vertex transfer and the optional link wall path."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute
from terra.fixed import fixed_case
from terra.response import analyze
from terra.sharp import LinkBoundary, Skin, score_wall, wall_diagnostics
from terra.study import estimate
from terra.wing import WingCase, build_wing


def case(name, **changes):
    c = json.loads((Path(__file__).parents[1] / "cases" / (name + ".json")).read_text())
    c.update(wall="sharp", threads=1)
    if c["kind"] == "wing":
        c.update(displaced_mass=False)
    c.update(changes)
    return c


def test_closed_surface_work_and_mass():
    cfg = case("wing-small")
    cfg.pop("kind")
    c = WingCase(**cfg)
    mesh, surface, solid = build_wing(c)
    assert isinstance(surface, Skin)
    rho = solid.materials[0].density
    assert solid.mass / solid.volumes.sum() == pytest.approx(rho)
    a, b, d = surface.reference[surface.triangles].transpose(1, 0, 2)
    area = 0.5 * np.cross(b - a, d - a)
    assert np.sum(area * a) / 3 == pytest.approx(solid.volumes.sum())
    np.testing.assert_allclose(area.sum(axis=0), 0, atol=1e-15)
    assert surface.area.sum() == pytest.approx(np.linalg.norm(area, axis=1).sum())
    edges = np.vstack([surface.triangles[:, [k, (k + 1) % 3]] for k in range(3)])
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert set(map(tuple, edges)) == set(map(tuple, edges[:, ::-1]))
    rng = np.random.default_rng(105)
    u = rng.normal(size=mesh.points.shape) * 1e-7
    v = rng.normal(size=mesh.points.shape)
    f = rng.normal(size=surface.reference.shape)
    wall = surface.wall(u, v)
    nodal = surface.distribute(f)
    assert np.sum(f * wall.velocity) == pytest.approx(np.sum(nodal * v))
    np.testing.assert_allclose(f.sum(axis=0), nodal.sum(axis=0), atol=1e-13)
    np.testing.assert_allclose(
        np.cross(wall.position, f).sum(axis=0),
        np.cross(mesh.points + u, nodal).sum(axis=0),
        atol=1e-13,
    )
    np.testing.assert_array_equal(wall.velocity, surface.H @ v)


def test_periodic_rings_and_sizing(tmp_path):
    cfg = case("section")
    assert estimate(cfg)["wall"] == "sharp"
    params = cfg.copy()
    params.pop("kind")
    c = fixed_case(params)
    surf = Skin(c.structural_geometry)
    y = surf.reference[:, 1]
    np.testing.assert_array_equal(
        surf.reference[y == 0][:, (0, 2)], surf.reference[y == c.dx][:, (0, 2)]
    )
    assert np.all(np.ptp(y[surf.triangles], axis=1) == c.dx)
    with pytest.raises(ValueError, match="displaced_mass"):
        estimate(case("wing-small", displaced_mass=True))
    with pytest.raises(ValueError, match="marker_dx"):
        estimate(case("section", marker_dx=0.5))
    with pytest.raises(ValueError, match="wall"):
        estimate(case("section", wall="wrong"))
    with pytest.raises(RuntimeError, match="ASTRA"):
        LinkBoundary(object(), surf)
    (tmp_path / "case.json").write_text(json.dumps(dict(cfg, wall="diffuse")))
    (tmp_path / "status.json").write_text('{"status":"complete","samples":10,"elapsed_s":2}')
    with pytest.raises(ValueError, match="pilot"):
        estimate(cfg, tmp_path)


def test_distinct_load_diagnostics():
    d = dict(
        links=100,
        fallback_links=2,
        solid_sites=43,
        uncovered_sites=1,
        covered_sites=2,
        solid_volume=1e-5,
        wall_mass_error=1e-6,
        wall_mass_correction=-1e-6,
        wall_transport_impulse=np.array([1e-4, -2e-4, 0.0]),
    )
    row = wall_diagnostics(d)
    assert "slip_rms_m_s" not in row
    score = {}
    score_wall(score, row)
    score_wall(score, wall_diagnostics(dict(d, wall_mass_error=-1e-6)))
    assert score["max_fallback_fraction"] == pytest.approx(0.02)
    assert score["sum_abs_wall_mass_error_kg"] == pytest.approx(2e-6)
    assert score["sum_wall_mass_error_kg"] == 0
    assert score["sum_wall_transport_y_Ns"] == pytest.approx(-4e-4)


def require_links():
    astra = pytest.importorskip("astra_les")
    if not hasattr(astra.Flow, "trial_surface"):
        pytest.skip("ASTRA build predates the optional link boundary")


@pytest.mark.astra
def test_symmetric_links(tmp_path):
    require_links()
    cfg = case("section", steps=160, ramp_steps=120, alpha_deg=0, snapshots=4)
    score = execute(cfg, tmp_path / "fixed")
    assert score["mean_CD"] > 0
    assert abs(score["mean_CL"]) < 1e-7
    assert score["total_links"] > 0
    assert score["total_covered_sites"] == score["total_uncovered_sites"] == 0
    assert "max_slip_rms_m_s" not in score


@pytest.mark.astra
@pytest.mark.parametrize("timing", ["endpoint", "impulse"])
def test_clamped_links_restart(tmp_path, timing):
    require_links()
    from terra.viewer import model

    cfg = case(
        "wing-small",
        steps=64,
        ramp_steps=40,
        snapshots=4,
        checkpoint_every=32,
        outer_time_scheme=timing,
    )
    path = tmp_path / "complete"
    score = execute(cfg, path)
    assert score["peak_tip_m"] > 0 and score["max_ratio"] <= 1
    assert model(path)["fields"]
    response = analyze(path)
    assert "links" in response
    assert "peak_slip_rms_fraction" not in response
    assert "projection_change_J" not in response["interface_work"]
    execute(dict(cfg, steps=32), tmp_path / "first")
    execute(cfg, tmp_path / "next", restart=tmp_path / "first" / "restart")
    if timing == "impulse":
        assert response["interface_work"]["sum_abs_time_quadrature_difference_J"] < 1e-14
        with pytest.raises(ValueError, match="incompatible restart"):
            execute(
                dict(cfg, outer_time_scheme="endpoint"),
                tmp_path / "wrong",
                restart=tmp_path / "first" / "restart",
            )
    fields = ("u", "v", "force", "pressure")
    with np.load(path / "fields.npz") as a, np.load(tmp_path / "next" / "fields.npz") as b:
        for key in fields:
            np.testing.assert_allclose(a[key][-1], b[key][-1], rtol=2e-9, atol=1e-11)


def test_exterior_timing_is_only_selected_for_link_impulses():
    from tools.wing_matrix import matrix

    base = case("wing-small", outer_time_scheme="impulse")
    base.pop("kind")
    WingCase(**base)
    for bad in [
        dict(outer_time_scheme="wrong"),
        dict(wall="diffuse"),
        dict(section_only=True),
        dict(mechanics="finite"),
        dict(support_motion="rotating"),
    ]:
        with pytest.raises(ValueError, match="outer_time_scheme"):
            WingCase(**dict(base, **bad))
    cases = matrix([16], [6], 1, boundary="radiation", collision="recursive", wall="sharp")
    for suffix in ["", "-half-dt"]:
        ref = cases["sharp-rec-rad-spring-6" + suffix + "-16"]
        for how in ["impulse", "endpoint"]:
            assert cases[f"sharp-rec-rad-spring-6-{how}{suffix}-16"] == dict(
                ref, outer_time_scheme=how
            )


def test_impulse_work_is_checked_pointwise():
    from tools.impulse_wing import exchange

    dt = 0.002
    t = dt * np.arange(1, 5)
    stream = np.array([1.0, 2.5, -3.5, 1.0])
    gap = np.array([0.1, 0.05, 0.02, 0.01])
    exact = stream + dt * gap
    row = exchange(t, dt, exact, stream, gap, "impulse")
    assert row["relative_absolute_quadrature_gap"] < 1e-15
    wrong = exact + np.array([0.1, -0.1, 0.0, 0.0])
    with pytest.raises(ValueError, match="impulse"):
        exchange(t, dt, wrong, stream, gap, "impulse")
    assert (
        exchange(t, dt, wrong, stream, gap, "endpoint")["total_absolute_quadrature_gap_J"] > 0.199
    )


def test_wall_controls_require_same_build_and_physical_inputs():
    from tools.impulse_wing import match_wall

    sharp = dict(
        astra_sha256={"solver": "abc"},
        source_sha256={"wing": "def"},
        wall="sharp",
        displaced_mass=False,
        cs=0.16,
    )
    marker = dict(sharp, wall="diffuse", displaced_mass=True)
    match_wall(sharp, marker)
    for changes in [
        dict(source_sha256={"wing": "other"}),
        dict(astra_sha256={}),
        dict(cs=0),
        dict(displaced_mass=False),
        dict(wall="sharp"),
    ]:
        with pytest.raises(ValueError):
            match_wall(sharp, dict(marker, **changes))


def test_cost_and_clock_of_increment_output(tmp_path):
    from types import SimpleNamespace

    from terra.harmonic_design import load_timing

    cfg = case("wing-small", steps=20, snapshots=5)
    pilot = estimate(cfg)
    impulse = dict(cfg, outer_time_scheme="impulse")
    extra = estimate(impulse)["snapshot_uncompressed_bytes"] - pilot["snapshot_uncompressed_bytes"]
    assert extra == 5 * int(np.prod(np.asarray(cfg["shape"]) + 1)) * 24
    empty = SimpleNamespace(filled=False, lattice=None)
    mixed = SimpleNamespace(outer_time_scheme="impulse", pockets=(empty,))
    assert load_timing(mixed) == "impulse"
    empty.filled = True
    assert load_timing(mixed) == "mixed"
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    (tmp_path / "status.json").write_text(
        json.dumps(dict(status="complete", samples=20, elapsed_s=30))
    )
    with pytest.raises(ValueError, match="pilot"):
        estimate(impulse, tmp_path)
