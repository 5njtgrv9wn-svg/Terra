"""Independent NACA geometry and work conservation after transfer."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from terra.cli import execute
from terra.mesh import compact_mesh, naca0012, skin
from terra.profile import ProfileSkin, wall_archive
from terra.study import estimate
from terra.wing import WingCase, build_wing


def case(name="wing-small", **change):
    cfg = json.loads((Path(__file__).parents[1] / "cases" / (name + ".json")).read_text())
    cfg.update(wall="sharp", skin_panels=24, threads=1)
    if cfg["kind"] in ("wing", "pitch"):
        cfg.update(displaced_mass=False)
    cfg.update(change)
    return cfg


@pytest.mark.parametrize(
    "alpha, nt,cosine", [(0, 1, 1.0), (5, 4, 1.0), (-19, 3, 0.0), (43, 5, 0.5)]
)
def test_geometry_and_traction(alpha, nt, cosine):
    cfg = case(
        shape=[9, 4, nt], alpha_deg=alpha, thickness_ratio=0.15, cosine=cosine, skin_panels=96
    )
    est = estimate(cfg)
    cfg.pop("kind")
    c = WingCase(**cfg)
    mesh = c.structural_geometry
    surf = ProfileSkin(mesh, c)
    pts, tri = surf.reference, surf.triangles
    a, b, d = pts[tri].transpose(1, 0, 2)
    da = np.cross(b - a, d - a) / 2
    volume = np.sum(a * da) / 3
    assert volume > 0
    assert volume == pytest.approx(est["fluid_section"]["section_area_m2"] * c.span_m, rel=2e-14)
    assert -0.0002 < est["fluid_section"]["relative_area_error"] < 0
    np.testing.assert_allclose(da.sum(axis=0), 0, atol=1.0e-15)
    x = pts[:, 0] / c.chord_m - 0.25
    z = pts[:, 2] / c.chord_m
    ct, st = np.cos(np.deg2rad(alpha)), np.sin(np.deg2rad(alpha))
    xi = x * ct - z * st + 0.25
    eta = x * st + z * ct
    assert xi.min() == pytest.approx(0, abs=1e-15)
    assert xi.max() == pytest.approx(1, abs=1e-15)
    free = np.isclose(pts[:, 1], c.span_m / 2)
    assert free.sum() == 2 * c.skin_panels
    profile = naca0012(np.clip(xi[free], 0, 1)) * 1.25
    profile[(xi[free] < 1e-14) | (xi[free] > 1 - 1e-14)] = 0
    np.testing.assert_allclose(abs(eta[free]), profile, atol=5e-15)
    edges = np.vstack([tri[:, [i, (i + 1) % 3]] for i in range(3)])
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert set(map(tuple, edges)) == set(map(tuple, edges[:, ::-1]))
    rng = np.random.default_rng(125)
    u, v = rng.normal(size=(2, *mesh.points.shape))
    u *= 1.0e-6
    f = rng.normal(size=pts.shape)
    F = surf.distribute(f)
    w = surf.wall(u, v)
    assert np.sum(F * v) == pytest.approx(np.sum(f * w.velocity), abs=3e-12)
    np.testing.assert_allclose(f.sum(axis=0), F.sum(axis=0), atol=3e-12)
    np.testing.assert_allclose(
        np.cross(w.position, f).sum(axis=0), np.cross(mesh.points + u, F).sum(axis=0), atol=1e-12
    )
    np.testing.assert_allclose(surf.H @ np.ones(len(mesh.points)), 1, atol=2e-15)
    # Global torque about a second axis under an exact rigid rotation.
    angle = 1.3
    co, si = np.cos(angle), np.sin(angle)
    R = np.array([[co, 0, -si], [0, 1, 0], [si, 0, co]])
    shift = np.array([0.01, -0.1, 0.25])
    X = mesh.points @ R + shift
    w = surf.wall(X - mesh.points, X)
    np.testing.assert_allclose(w.position, pts @ R + shift, atol=2e-15)
    np.testing.assert_allclose(w.velocity, w.position, atol=2e-15)


def test_profile_on_a_binary_core():
    cfg = case()
    cfg.pop("kind")
    c = WingCase(**cfg)
    mesh, wall, _ = build_wing(c)
    cells = np.flatnonzero(skin(mesh.shape))
    nodes = np.unique(mesh.cells[cells])
    cut = compact_mesh(mesh, nodes, cells)
    assert len(cut.points) < len(mesh.points)
    p = ProfileSkin(cut, c)
    np.testing.assert_array_equal(p.reference, wall.reference)
    np.testing.assert_array_equal(p.triangles, wall.triangles)
    rng = np.random.default_rng(96)
    f = rng.normal(size=p.reference.shape)
    F = wall.distribute(f)
    np.testing.assert_array_equal(F[nodes], p.distribute(f))
    assert np.sum(abs(F[np.setdiff1d(np.arange(len(F)), nodes)])) == 0
    assert wall_archive(wall).keys() == wall_archive(p).keys()


@pytest.mark.parametrize(
    "params",
    [dict(wall="diffuse"), dict(skin_panels=1), dict(skin_panels=True), dict(skin_panels=6.5)],
)
def test_invalid_profile_options(params):
    with pytest.raises(ValueError, match="skin_panels"):
        estimate(case(**params))


@pytest.mark.astra
@pytest.mark.parametrize("name", ["section", "wing-small", "gjerek-section", "pitch-forced"])
def test_profile_flow_and_archive(tmp_path, name):
    pytest.importorskip("astra_les")
    cfg = case(name, steps=60, ramp_steps=25, snapshots=3)
    if name in ("wing-small", "gjerek-section"):
        cfg["checkpoint_every"] = 30
    if name == "gjerek-section":
        cfg["cells_per_chord"] = 16
    if name == "section":
        cfg["alpha_deg"] = 0
    if name == "pitch-forced":
        cfg["pitch"].update(hold_chords=0.0, rise_cycles=0.1)
        cfg["cells_per_chord"] = 8
    out = tmp_path / "case"
    score = execute(cfg, out)
    assert score["total_links"] > 0
    if name == "section":
        assert abs(score["mean_CL"]) < 1.0e-6
    with np.load(out / "fields.npz") as r:
        vertices = r["wall_points"]
        points = r["points"]
        H = csr_matrix(
            (r["wall_map_data"], r["wall_map_indices"], r["wall_map_indptr"]),
            shape=(len(vertices), len(points)),
        )
        reconstructed = H @ points
        # One lattice pitch represents the physical span for the mounted section.
        cols = [0, 2] if name == "gjerek-section" else [0, 1, 2]
        np.testing.assert_allclose(vertices[:, cols], reconstructed[:, cols], atol=2.0e-15)
    if name == "wing-small":
        execute(dict(cfg, steps=30), tmp_path / "half")
        restart = tmp_path / "half" / "restart"
        execute(cfg, tmp_path / "repeat", restart=restart)
        with np.load(out / "fields.npz") as a, np.load(tmp_path / "repeat" / "fields.npz") as b:
            np.testing.assert_allclose(a["force"][-1], b["force"][-1], atol=1e-12)
        with pytest.raises(ValueError):
            execute(dict(cfg, skin_panels=32), tmp_path / "mismatch", restart=restart)
