"""Span-varying sections through geometry, conservative transfer and archives."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra import enclosed, pockets
from terra.beam_sweep import signature as beam_signature
from terra.design import saved_wing_loads
from terra.finite import Finite
from terra.layup import material_summary
from terra.mesh import chord_stations, naca0012, wing
from terra.ply import _restore
from terra.profile import _surface_indices
from terra.study import _case, dry_model, estimate, section_resolution
from terra.sweep import _signature as spring_signature
from terra.wing import WingCase, _signature, build_wing

_SCALE = (1.15, 0.75, 1.25, 0.65, 0.9)


def _input(name):
    return json.loads((Path(__file__).parents[1] / "cases" / (name + ".json")).read_text())


def _wing(**changes):
    cfg = _input("wing-small")
    del cfg["kind"]
    cfg.update(shape=[6, 4, 4], modes=2, threads=1, section_thickness_scale=_SCALE)
    cfg.update(changes)
    return WingCase(**cfg)


def _box():
    return dict(
        name="gas", cells=[[1, 1, 1], [4, 3, 3]], rho_kg_m3=1.2, sound_m_s=343, initial_Pa=250
    )


@pytest.mark.parametrize(
    "values",
    [1, [], _SCALE[:-1], _SCALE + (1,), np.asarray(_SCALE)]
    + [[1, 1, x, 1, 1] for x in (False, True, "1", [1], -1, 0, 4, 10**400, np.inf, np.nan)],
)
def test_station_input(values):
    kw = dict(thickness_ratio=0.25, section_thickness_scale=values)
    with pytest.raises(ValueError, match="section_thickness_scale"):
        _wing(**kw)
    with pytest.raises(ValueError, match="section_thickness_scale"):
        wing(1, 2, 0, [3, 4, 1], **kw)


def test_immutable_stations_and_inheritance():
    values = [1, 1.1, 1.2, 1, 0.9]
    c = _wing(section_thickness_scale=values)
    values[1] = 3
    assert c.section_thickness_scale == (1, 1.1, 1.2, 1, 0.9)
    assert all(type(x) is float for x in c.section_thickness_scale)
    assert replace(c, alpha_deg=0).section_thickness_scale == c.section_thickness_scale
    assert WingCase(**json.loads(json.dumps(asdict(c)))) == c
    with pytest.raises(ValueError, match="section_thickness_scale"):
        replace(c, shape=(6, 2, 4))
    with pytest.raises(ValueError, match="collapses"):
        _ = _wing(section_thickness_scale=[1, 1, 1e-60, 1, 1]).structural_geometry


@pytest.mark.parametrize(
    "name", ["wing-springs", "beam-wing", "pitch-forced", "wing-rigid", "section"]
)
def test_reject_unsupported_geometry(name):
    cfg = _input(name)
    cfg["section_thickness_scale"] = [1] * (cfg["shape"][1] + 1)
    with pytest.raises(ValueError, match="section_thickness_scale"):
        estimate(cfg)


@pytest.mark.parametrize("name", ["wing-springs", "beam-wing"])
def test_existing_sweep_signatures_omit_unset_field(tmp_path, name):
    cfg = _input(name)
    cfg.update(gust_amplitude_m_s=0.0002, gust_cycles=1, gust_frequency_Hz=8.0)
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    meta = dict(
        astra_sha256={"a": "b"},
        source_sha256={"c": "d"},
        astra=_case(cfg).flow_options,
        material={},
    )
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    key = (
        beam_signature(tmp_path)[1]["model"]
        if name == "beam-wing"
        else spring_signature(tmp_path)[1]
    )
    assert "section_thickness_scale" not in key


def test_section_normal_before_rotation():
    nc, ns, nt = 7, 4, 3
    c, span, angle, ratio, axis = 0.125, 0.4, -27, 0.15, 0.41
    mesh = wing(
        c,
        span,
        angle,
        (nc, ns, nt),
        cosine=0.4,
        thickness_ratio=ratio,
        axis_fraction=axis,
        section_thickness_scale=_SCALE,
    )
    x, y, z = (mesh.points[mesh.indices] / c).transpose(3, 0, 1, 2)
    a = np.deg2rad(angle)
    u = (x - axis) * np.cos(a) - z * np.sin(a) + axis
    h = (x - axis) * np.sin(a) + z * np.cos(a)
    target, ordinate, t = np.meshgrid(
        chord_stations(nc, cosine=0.4),
        np.linspace(0, span / c, ns + 1),
        np.linspace(-1, 1, nt + 1),
        indexing="ij",
    )
    assert_allclose(u, target, atol=5e-16)
    assert_allclose(y, ordinate, atol=5e-16)
    assert_allclose(
        h, naca0012(target) * t * ratio / 0.12 * np.array(_SCALE)[None, :, None], atol=5e-16
    )


@pytest.mark.parametrize("wall,panels", [("diffuse", 0), ("sharp", 0), ("sharp", 17)])
def test_identity_geometry_restart_hash_and_virtual_work(wall, panels):
    c = _wing(wall=wall, displaced_mass=wall == "diffuse", skin_panels=panels)
    base = replace(c, section_thickness_scale=None)
    unit = replace(c, section_thickness_scale=[1] * 5)
    m0, s0, d0 = build_wing(base)
    m1, s1, d1 = build_wing(unit)
    assert "section_thickness_scale" not in _signature(base, d0)
    for x, y in [(m0.points, m1.points), (s0.reference, s1.reference), (d0.volumes, d1.volumes)]:
        assert_array_equal(x, y)
    assert _signature(base, d0)["grid"] == _signature(unit, d1)["grid"]
    mesh, surface, solid = build_wing(c)
    assert_array_equal(mesh.cells, m0.cells)
    if wall == "sharp":
        a, b, d = surface.reference[surface.triangles].transpose(1, 0, 2)
        volume = np.sum(a * np.cross(b - a, d - a)) / 6
        est = estimate(dict(kind="wing", **asdict(c)))
        row = est["fluid_section" if panels else "section"]
        assert_allclose(row["triangulated_wall_volume_m3"], volume, rtol=1e-13)
        assert abs(volume - row["section_area_m2"] * c.span_m) > 1e-8 * volume
    sig = _signature(c, solid)
    assert sig["grid"] != _signature(base, d0)["grid"]
    assert sig["section_thickness_scale"] == list(_SCALE)
    assert sig == _signature(replace(c, threads=2), solid)
    rng = np.random.default_rng(21)
    gradient, shift = rng.normal(size=(3, 3)), rng.normal(size=3)
    velocity = mesh.points @ gradient + shift
    v_wall = surface.wall(np.zeros_like(velocity), velocity).velocity
    assert_allclose(v_wall, surface.reference @ gradient + shift, atol=2e-15)
    force = rng.normal(size=v_wall.shape)
    nodal = surface.distribute(force)
    assert_allclose((force * v_wall).sum(), (nodal * velocity).sum(), atol=2e-13)
    assert_allclose(
        np.cross(mesh.points, nodal).sum(0), np.cross(surface.reference, force).sum(0), atol=2e-14
    )


def test_actual_untrimmed_shape_and_domain_margin():
    c = _wing(
        wall="sharp",
        displaced_mass=False,
        skin_panels=21,
        thickness_ratio=0.15,
        alpha_deg=23,
        cosine=0.2,
        pockets=[_box()],
    )
    _, surface, _ = build_wing(c)
    _, ns, nt = c.shape
    (i, j, k), _ = _surface_indices(c.skin_panels, ns, nt, True)
    a = np.deg2rad(c.alpha_deg)
    x, y, z = (surface.reference / c.chord_m).T
    xi = 0.5 * (1 - np.cos(i * np.pi / c.skin_panels))
    t = np.where((i == 0) | (i == c.skin_panels), 0, 2 * k / nt - 1)
    assert_allclose((x - 0.25) * np.cos(a) - z * np.sin(a) + 0.25, xi, atol=2e-15)
    assert_allclose(y, j / ns * c.span_m / c.chord_m, atol=2e-15)
    assert_allclose(
        (x - 0.25) * np.sin(a) + z * np.cos(a),
        t * naca0012(xi) * 1.25 * np.array(_SCALE)[j],
        atol=2e-15,
    )
    # A two-station chord misses the maximum height between its tiny trimmed ends.
    coarse = _wing(
        wall="sharp",
        displaced_mass=False,
        alpha_deg=0,
        shape=[1, 4, 1],
        cells_per_chord=16,
        clearance=[1, 1, 1, 0.35],
        section_thickness_scale=[1, 1, 6, 1, 1],
    )
    build_wing(coarse)
    with pytest.raises(ValueError, match="clearance"):
        build_wing(replace(coarse, skin_panels=21))


@pytest.mark.parametrize("mechanics", ["linear", "finite"])
def test_cell_volume_and_dry_mass_are_affine_for_fixed_topology(mechanics):
    c = _wing(mechanics=mechanics, displaced_mass=False)
    scale = np.array(_SCALE)
    other = replace(c, section_thickness_scale=None)
    blend = replace(c, section_thickness_scale=tuple(0.7 + 0.3 * scale))
    d0, d1, d2 = (build_wing(case)[2] for case in (other, c, blend))
    assert_allclose(
        d1.volumes.reshape(c.shape),
        d0.volumes.reshape(c.shape) * ((scale[:-1] + scale[1:]) / 2)[None, :, None],
        rtol=2e-12,
    )
    assert_allclose(d2.volumes, 0.7 * d0.volumes + 0.3 * d1.volumes, rtol=2e-12)
    assert_allclose(d2.mass, 0.7 * d0.mass + 0.3 * d1.mass, rtol=1e-13)
    assert d1.volumes.sum() == pytest.approx(
        section_resolution(c)["section_area_m2"] * c.span_m, rel=1e-13
    )
    if mechanics == "finite":
        assert not d1.enhanced
        q = Finite(d1).gauss(0.01 * d1.points)
        assert_allclose(q.F, np.broadcast_to(1.01 * np.eye(3), q.F.shape), atol=2e-13)


def test_wet_cells_pressure_work_and_inner_lattice_estimate():
    c = _wing(wall="sharp", displaced_mass=False, pockets=[_box()], cells_per_chord=64)
    mesh, _, solid = build_wing(c)
    _, _, full = build_wing(replace(c, pockets=()))
    (region,) = pockets.regions(c, mesh)
    void, _ = pockets.masks(c)
    assert_allclose(solid.volumes, full.volumes[~void], rtol=1e-13)
    assert_allclose(region.flow.volume, full.volumes[void].sum(), rtol=1e-13)
    assert_array_equal(region.flow.points[region.flow.wet_faces], mesh.points[region.surface.faces])
    force = pockets.force(region)
    assert_allclose(force.sum(0), 0, atol=2e-15)
    assert_allclose(
        (mesh.points * force).sum(), 3 * region.flow.mean_pressure * region.flow.volume, rtol=1e-13
    )
    cfg = dict(kind="wing", **asdict(c))
    cfg["pockets"][0].update(lattice=dict(nu_m2_s=1.5e-5), sound_m_s=20, initial_Pa=0)
    p = _case(cfg).pockets[0]
    grid = enclosed.options(c, p, region.flow.points)
    assert estimate(cfg)["sealed_lattices"]["gas"]["shape"] == grid["shape"]


def test_irregular_void_affinity_and_dry_projection():
    # Keep one corner of the rectangular box as part of the solid.
    cavity = _box()
    cell_ids = np.arange(6 * 4 * 4).reshape(6, 4, 4)[1:4, 1:3, 1:3].ravel()[1:]
    cavity.update(cell_ids=cell_ids.tolist(), filled=False, initial_Pa=0)
    c = _wing(wall="sharp", displaced_mass=False, pockets=[cavity])
    mesh, _, solid = build_wing(c)
    assert_array_equal(mesh.cell_ids, np.delete(np.arange(6 * 4 * 4), cell_ids))
    zero, _, freq, mass, y, _, _ = dry_model(dict(kind="wing", **asdict(c)))
    assert zero.alpha_deg == 0 and zero.section_thickness_scale == _SCALE
    assert mass == pytest.approx(solid.mass, rel=1e-13)
    assert_allclose(y, np.linspace(0, c.span_m, c.shape[1] + 1))
    assert np.all(freq > 0)
    base = build_wing(replace(c, section_thickness_scale=None))[2]
    s = np.array(_SCALE)
    j = np.unravel_index(mesh.cell_ids, c.shape)[1]
    assert_allclose(solid.volumes, base.volumes * (s[j] + s[j + 1]) / 2, rtol=2e-12)
    wet = replace(c, pockets=[replace(c.pockets[0], filled=True)])
    (region,) = pockets.regions(wet, mesh)
    full = build_wing(replace(c, pockets=()))[2]
    assert_allclose(region.flow.volume, full.volumes[cell_ids].sum(), rtol=1e-13)


@pytest.mark.parametrize("wall", ["sharp", "diffuse"])
def test_section_estimate_and_pilot_identity(tmp_path, wall):
    c = _wing(
        cells_per_chord=36,
        wall=wall,
        skin_panels=30 if wall == "sharp" else 0,
        displaced_mass=wall != "sharp",
    )
    cfg = dict(kind="wing", **asdict(c))
    est = estimate(cfg)
    cells = c.thickness_ratio * c.cells_per_chord * np.array(_SCALE)
    assert_allclose(est["thickness_cells_by_station"], cells)
    assert est["thickness_cells"] == pytest.approx(cells.max())
    for key in ["section", "fluid_section"] if wall == "sharp" else ["section"]:
        values = est[key]
        rows = [
            section_resolution(
                replace(c, section_thickness_scale=None, thickness_ratio=s * c.thickness_ratio),
                fluid=key == "fluid_section",
            )
            for s in _SCALE
        ]
        assert_allclose(values["station_areas_m2"], [row["section_area_m2"] for row in rows])
        assert_allclose(
            values["station_max_thickness_cells"], [row["max_thickness_cells"] for row in rows]
        )
        for name in (k for k in rows[0] if k.startswith("chord_fraction_thinner")):
            expected = [row[name] for row in rows]
            assert_allclose(values["station_" + name], expected, atol=1e-14)
            assert values[name] == pytest.approx(max(expected))
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    (tmp_path / "status.json").write_text('{"status":"complete","samples":2,"elapsed_s":0.01}')
    assert estimate(cfg, tmp_path)["projected_wall_s"] == pytest.approx(0.005 * c.steps)
    with pytest.raises(ValueError, match="pilot"):
        estimate(dict(cfg, section_thickness_scale=_SCALE[::-1]), tmp_path)


def test_cut_angles_ply_recovery_and_saved_loads(tmp_path):
    layers = _input("wing-composite")["material"]
    c = _wing(
        wall="sharp", displaced_mass=False, pockets=[_box()], material=layers[:3] + layers[-1:]
    )
    mesh, _, solid = build_wing(c)
    arrays = dict(
        points=mesh.points, cells=mesh.cells, node_ids=mesh.node_ids, cell_ids=mesh.cell_ids
    )
    np.savez(tmp_path / "binary.npz", **arrays)
    meta = dict(case=asdict(c), material=material_summary(solid), structural_mass_kg=solid.mass)
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    target = replace(c, alpha_deg=-10)
    reloaded, _, _ = build_wing(target, tmp_path)
    assert_array_equal(reloaded.points, target.structural_geometry.points[mesh.node_ids])
    with pytest.raises(ValueError, match="geometry"):
        build_wing(replace(target, section_thickness_scale=None), tmp_path)
    saved = dict(
        arrays,
        volume=solid.volumes,
        material_ids=np.array([m.id for m in solid.materials]),
        orientations=solid.orientations,
    )
    rebuilt, ids = _restore(asdict(c), meta, saved)
    assert_array_equal(ids, mesh.cell_ids)
    assert_array_equal(rebuilt.volumes, solid.volumes)
    (tmp_path / "status.json").write_text('{"status":"complete","samples":0}')
    force = np.zeros_like(mesh.points)
    force[mesh.nodes("tip"), 2] = 3
    np.savez(tmp_path / "fields.npz", **arrays, force=force[None], step=[1])
    f, _, _, _ = saved_wing_loads(c, c.structural_geometry, tmp_path, 1)
    assert_array_equal(f[0, mesh.node_ids], force)
    old = replace(c, section_thickness_scale=None)
    with pytest.raises(ValueError, match="envelope"):
        saved_wing_loads(old, old.structural_geometry, tmp_path, 1)
