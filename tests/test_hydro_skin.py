"""Curved foil load transfer and vertical grid-placement controls, no CFD required."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from terra.hydrofoil import Hydrofoil, MirrorBoundary, specimen, surface
from terra.profile import wall_archive
from terra.viewer import _wall_contour, _wall_sections
from tools.hydro_skin import (
    audit,
    components,
    criteria,
    occupancy,
    section_grid,
    static_projection,
    verify_motion,
    volume,
)
from tools.hydrofoil import configurations


def case(name="moving-24-skin"):
    raw = configurations(threads=5)[name]
    return Hydrofoil(**{k: v for k, v in raw.items() if k != "kind"})


def test_controls_preserve_geometry_and_flow_settings():
    base = case("moving-24")
    assert base.threads == 5 and not base.skin_panels and not base.offset_dx
    assert base.flow_options["shape"] == (181, 138, 69)
    assert wall_archive(surface(base, specimen(base))) == {}
    for suffix, panels, offset in [
        ("skin", 96, 0.0),
        ("minus", 0, -0.25),
        ("plus", 0, 0.25),
        ("skin-minus", 96, -0.25),
        ("skin-plus", 96, 0.25),
    ]:
        c = case("moving-24-" + suffix)
        assert c == replace(base, skin_panels=panels, offset_dx=offset, threads=1)
        assert (c.dt_s * c.steps, c.dt_s * c.rigid_steps) == pytest.approx((0.05, 2.0))
        np.testing.assert_array_equal(specimen(c).points, specimen(base).points)
        dz = np.subtract(c.flow_options["origin"], base.flow_options["origin"])
        np.testing.assert_allclose(dz, [0, 0, offset * base.dx], atol=1e-16)
        pilot = case("pilot-moving-24-" + suffix)
        assert pilot == replace(c, rigid_steps=200, ramp_steps=80, steps=16, snapshots=3)


def test_invalid_grid_and_tessellation_options():
    c = case()
    for k in [-1, 1, True, 15.0, 15]:
        with pytest.raises(ValueError, match="skin_panels"):
            replace(c, skin_panels=k)
    with pytest.raises(ValueError, match="sharp"):
        replace(c, wall="diffuse")
    for shift in [-0.51, True, np.nan, "0.25"]:
        with pytest.raises(ValueError, match="offset"):
            replace(c, offset_dx=shift)
    with pytest.raises(ValueError, match="periodic"):
        replace(c, offset_dx=0.25, confinement="mirror-z")


@pytest.mark.parametrize(
    "profile,shape,panels",
    [
        ("tutorial", (16, 24, 4), 96),
        ("tutorial", (12, 6, 3), 29),
        ("nominal", (12, 6, 3), 32),
    ],
)
def test_refined_coordinates_wrench_and_virtual_work(profile, shape, panels):
    c = replace(case(), profile=profile, shape=shape, skin_panels=panels)
    mesh = specimen(c)
    s = surface(c, mesh)
    target = replace(c, shape=(panels, shape[1], 16), skin_panels=0)
    exact = surface(target, specimen(target))
    # Exact coordinates of a separately generated wing, including the end
    # faces. Do not compare to points re-evaluated through the tested map.
    np.testing.assert_allclose(s.reference, exact.reference, atol=2e-16, rtol=0.0)
    np.testing.assert_array_equal(s.triangles, exact.triangles)
    np.testing.assert_allclose(s.H @ np.ones(len(mesh.points)), 1.0, atol=2e-14, rtol=0.0)
    assert np.isin(s.H.indices, np.unique(s.faces)).all()
    rng = np.random.default_rng(83)
    gradient = rng.normal(size=(3, 3))
    shift = rng.normal(size=3)
    v = mesh.points @ gradient + shift
    np.testing.assert_allclose(s.H @ v, exact.reference @ gradient + shift, atol=2e-14, rtol=0.0)
    # Arbitrary small non-affine motion and unrelated velocity and reactions.
    u = rng.normal(scale=1e-7, size=mesh.points.shape)
    v = rng.normal(size=u.shape)
    u[mesh.nodes("root")] = 0
    v[mesh.nodes("root")] = 0
    wall = s.wall(u, v)
    root = exact.reference[:, 1] == 0
    np.testing.assert_array_equal(wall.velocity[root], 0.0)
    np.testing.assert_array_equal(wall.position[root], s.reference[root])
    f = rng.normal(size=wall.position.shape)
    g = s.distribute(f)
    np.testing.assert_allclose(g.sum(0), f.sum(0), atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(
        np.cross(mesh.points + u, g).sum(0), np.cross(wall.position, f).sum(0), atol=1e-12, rtol=0.0
    )
    assert np.sum(v * g) == pytest.approx(np.sum(wall.velocity * f), abs=1e-11)


@pytest.mark.parametrize("mirror_z", [False, True])
def test_clamped_mirror_preserves_wrench_and_velocity(mirror_z):
    c = replace(case(), shape=(8, 6, 2), skin_panels=24)
    mesh = specimen(c)
    s = surface(c, mesh)
    rng = np.random.default_rng(96)
    u = rng.normal(size=mesh.points.shape, scale=1e-7)
    v = rng.normal(size=u.shape)
    u[mesh.nodes("root")] = 0
    v[mesh.nodes("root")] = 0
    wall = s.wall(u, v)
    b = MirrorBoundary(SimpleNamespace(step=1), s, wall.position, mirror_z=mirror_z)
    points = b.positions(wall.position)
    count = b.specimens
    forces = rng.normal(size=points.shape)
    g = s.distribute(b.fold(forces))
    # Undo each spatial reflection independently. The root is shared, so
    # its vertices occur only on the unreflected half of a span pair.
    x, f = points.copy(), forces.copy()
    span_pair = len(x) // (2 if mirror_z else 1)
    if mirror_z:
        x[span_pair:, 2] = 0.23 - x[span_pair:, 2]
        f[span_pair:, 2] *= -1
    for k in range(0, len(x), span_pair):
        x[k + s.count : k + span_pair, 1] *= -1
        f[k + s.count : k + span_pair, 1] *= -1
    np.testing.assert_allclose(g.sum(0), f.sum(0) / count, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(
        np.cross(mesh.points + u, g).sum(0), np.cross(x, f).sum(0) / count, atol=1e-12, rtol=0.0
    )
    assert np.sum(v * g) == pytest.approx(
        np.sum(b.reflect(wall.velocity) * forces) / count, abs=1e-12
    )
    # Check every edge of the welded moving wall, including the clamp.
    tri = b.triangles
    edges = np.stack([tri, np.roll(tri, 1, axis=1)], axis=-1).reshape(-1, 2)
    forward = np.unique(edges, axis=0)
    assert len(forward) == len(edges)
    np.testing.assert_array_equal(forward, np.unique(edges[:, ::-1], axis=0))
    p, q, r = points[tri].transpose(1, 0, 2)
    area = np.cross(q - p, r - p) / 2
    np.testing.assert_allclose(area.sum(0), 0, atol=1e-15)
    assert np.sum(p * area) / (3 * count) > 0
    assert volume(wall.position, s.triangles) == pytest.approx(
        np.sum(p * area) / (3 * count), abs=1e-15
    )


def test_coefficient_rotation_and_completed_run_guard(tmp_path):
    alpha = np.deg2rad(15)
    cn, ca = components(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    np.testing.assert_allclose(cn, [np.cos(alpha), np.sin(alpha)])
    np.testing.assert_allclose(ca, [-np.sin(alpha), np.cos(alpha)])
    np.testing.assert_allclose(cn**2 + ca**2, 1.0)
    for name, value in (
        ("case", configurations()["pilot-moving-24-skin"]),
        ("metadata", {}),
        ("status", dict(status="running", samples=15)),
    ):
        (tmp_path / (name + ".json")).write_text(json.dumps(value))
    with pytest.raises(ValueError, match="incomplete run"):
        audit(tmp_path)


def test_occupancy_events_use_changes_in_paired_force_without_filtering():
    control = dict(CL=np.arange(5), CD=np.arange(5) * 0.3)
    h = dict(
        solid_sites=np.array([9, 8, 8, 8, 11]),
        covered_sites=np.array([0, 0, 1, 0, 3]),
        uncovered_sites=np.array([0, 1, 1, 0, 0]),
        links=np.full(5, 50),
        fallback_links=np.arange(5),
        CL=control["CL"] + [1, 3, 7, 7.5, 9],
        CD=control["CD"] + [2, 1, 1, 1, 1],
    )
    result = occupancy(h, control, 9)
    assert result["changed_steps"] == 3  # Includes a swap with no net change.
    assert (result["covered"], result["uncovered"]) == (4, 2)
    assert result["fallback_links"] == 10
    assert result["CL"]["changed"] == dict(maximum=4.0, median=2.0)
    assert result["CL"]["largest_step"] == 3
    assert result["CL"]["unchanged"] == dict(maximum=1.0, median=0.75)
    assert result["CD"]["unchanged"]["maximum"] == 2.0  # First release increment.
    with pytest.raises(ValueError, match="solid site"):
        occupancy(h, control, 8)
    h["solid_sites"][:] = 9
    h["covered_sites"][:] = h["uncovered_sites"][:] = 0
    assert occupancy(h, control, 9)["CL"]["changed"] is None
    h["uncovered_sites"][1] = -1
    with pytest.raises(ValueError, match="invalid count"):
        occupancy(h, control, 9)


def test_straight_section_census_includes_end_caps():
    # An open square-based pyramid with 0.1 mm spacing. Four interior
    # sites and all but the centre of a 3 x 3 cluster within 40 µm.
    c = SimpleNamespace(dx=1e-4, flow_options={"origin": (0, 0, 0)})
    points = [
        [0.25, 0, 0.25],
        [2.25, 0, 0.25],
        [2.25, 0, 2.25],
        [0.25, 0, 2.25],
        [1.25, 1, 1.25],
    ]
    faces = np.array([[j, (j + 1) % 4, 4] for j in range(4)])
    skin = SimpleNamespace(reference=c.dx * np.array(points), triangles=faces)
    for winding in (faces, faces[:, ::-1]):
        skin.triangles = winding
        result = section_grid(c, skin)
        assert result["inside"] == 4 and result["within_40um"] == 8
        assert result["closest_um"] == pytest.approx(25.0)
    skin.triangles = faces[:-1]
    with pytest.raises(ValueError, match="root boundary"):
        section_grid(c, skin)


def test_original_bands_kept_for_all_arms_and_incomplete_periods():
    peak = dict(first_ms=9.6, first_um=32, Hz=54.0, bin_Hz=70.0)
    assert all(criteria(0.45, 0.22, peak).values())
    peak.update(first_ms=9.61, first_um=None, Hz=None)
    scores = criteria(0.51, 0.179, peak)
    assert [k for k, v in scores.items() if v] == ["fourier"]


def test_static_footprint_preserves_sign_work_and_modal_orientation():
    mesh = SimpleNamespace(indices=np.arange(8).reshape(2, 2, 2))
    modes = np.zeros((2, 8, 3))
    modes[0, 2:4, 2] = [0, 2]  # Top/bottom average of +1.
    modes[1, 2:4, 2] = -2
    modes[0, 5, 0], modes[1, 6, 1] = -4, 5
    frequency = np.array([1, 2]) / (2 * np.pi)
    load = np.zeros((8, 3))
    load[5, 0], load[6, 1] = 3e-6, 0.4e-6
    for sign in (-1, 1):
        footprint = static_projection(mesh, sign * modes, frequency, load)
        np.testing.assert_allclose(footprint.sum(0), [-12, -1, 0])
        assert np.count_nonzero(footprint) == 2


def test_release_audit_rejects_clock_drift_energy_and_force_discrepancies():
    c = case("pilot-moving-24-skin")
    step = np.arange(1, c.steps + 1)
    fields = dict(
        step=step,
        fluid_step=c.rigid_steps + step,
        iterations=np.full(c.steps, 3),
        ratio=np.full(c.steps, 0.5),
        work_J=np.full(c.steps, 0.1),
        kinetic_J=step * 0.025,
        elastic_J=step * 0.075,
        energy_error_J=np.zeros_like(step),
        interior_inertia_lift_N=np.zeros_like(step),
        CL=step * 0.1,
        CD=step * 0.02,
        CL_exterior_estimate=step * 0.1,
        CD_exterior_estimate=step * 0.02,
    )
    dry = dict(initial_energy_J=0.0, errors=dict(energy_J=0.0))
    verify_motion(fields, c, dry)
    for name in ("ratio", "fluid_step", "work_J", "interior_inertia_lift_N", "CL", "CD"):
        with pytest.raises(ValueError):
            verify_motion({**fields, name: fields[name] + 1}, c, dry)
    dry["errors"]["force_N"] = 1e-5
    with pytest.raises(ValueError, match="modal audit"):
        verify_motion(fields, c, dry)


def test_saved_wall_replays_the_fluid_contour():
    c = replace(case(), shape=(8, 6, 2), skin_panels=24)
    mesh = specimen(c)
    s = surface(c, mesh)
    fields = wall_archive(s)
    H = csr_matrix(
        tuple(fields["wall_map_" + k] for k in ("data", "indices", "indptr")), shape=s.H.shape
    )
    np.testing.assert_allclose(H @ mesh.points, fields["wall_points"], atol=1e-15)
    slice_y = 0.07166666666667
    contour = _wall_contour(fields["wall_points"], fields["wall_triangles"], slice_y)
    assert np.ptp(contour[:, 0]) > 0.07
    fields.update(points=mesh.points, u=np.zeros((2, *mesh.points.shape)))
    frames = _wall_sections(fields, slice_y)
    assert len(frames) == 2


def test_published_load_and_pressure_records_are_paired():
    root = Path(__file__).resolve().parents[1] / "docs" / "studies"
    runs = json.loads((root / "hydro-skin.json").read_text())
    checks = json.loads((root / "hydro-impulse.json").read_text())
    by_control = {c["control"]: c for c in checks}
    expected = {"moving-24", "moving-24-skin", "moving-24-minus", "moving-24-plus"}
    assert len(runs) == 4 and {r["control"] for r in runs} == expected
    assert len({r["astra"] for r in runs}) == 1
    for r in runs:
        response = by_control[r["control"]]
        scale = response["measurement_scale"]
        assert scale["release_sha256"] == r["release_sha256"]
        assert r["release_cut_sites"] == response["sites"]
        assert scale["rest_pressure_Pa"] == pytest.approx(r["release_rest_pressure_increment_Pa"])
        np.testing.assert_allclose(
            scale["at_rest_CD_CL_CMy"],
            np.array(response["CD_CL_CMy_per_Cp"]) * r["release_rest_pressure_increment_Pa"] / 500,
        )
        for axis in ("chord", "span", "force"):
            assert sum(r["static_release_um_by_" + axis]) == pytest.approx(r["static_release_um"])
        for key in ("CL", "CD"):
            assert np.mean(r["rigid_quarters"][key]) == pytest.approx(r[key])
        assert r["within_original_bands"] == criteria(r["CL"], r["CD"], r["released"])
        # The spectrum uses the demeaned record. The time-domain RMS includes the mean.
        paired = r["motion_minus_rigid"]["CL"]
        sigma = r["spectra"]["moving_minus_rigid_lift"]["rms"]
        assert paired["rms"] ** 2 == pytest.approx(sigma**2 + paired["mean"] ** 2)
