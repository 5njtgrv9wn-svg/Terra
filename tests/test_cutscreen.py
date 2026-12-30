"""From a compact 5-degree cut to an incidence-free stability calculation."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra.cli import execute, main, read_case
from terra.layup import clamped_wing
from terra.mesh import compact_mesh
from terra.mount import Mount, MountedWing
from terra.output import save_json, sha256
from terra.study import dry_model
from terra.wing import WingCase, build_wing


@pytest.fixture
def specimen(tmp_path):
    folder = tmp_path / "design"
    folder.mkdir()
    case = read_case(Path(__file__).parents[1] / "cases" / "wing-springs.json")
    case.pop("kind")
    case.update(shape=[6, 8, 4], modes=4)
    case["mount"]["mass_reference"] = "uncut"
    c = WingCase(**case)
    source = replace(c, alpha_deg=5.0, mount=None)
    mesh = source.structural_geometry
    mask = np.ones(c.shape, dtype=bool)
    mask[2:4, 3:5, 1:3] = False
    ids = np.flatnonzero(mask)
    cut = compact_mesh(mesh, np.unique(mesh.cells[ids]), ids)
    np.savez(
        folder / "binary.npz",
        node_ids=cut.node_ids,
        cell_ids=cut.cell_ids,
        cells=cut.cells,
        points=cut.points,
    )
    save_json(folder / "metadata.json", dict(case=dict(case, alpha_deg=5.0, mount=None)))
    return folder, c, dict(case, kind="wing")


def test_inertia_removed_from_actual_mount_and_constant_fixture(specimen):
    folder, c, _ = specimen

    def model(meshcase, design):
        mesh, _, solid = build_wing(meshcase, design)
        basis = solid.modes(c.modes)
        return mesh, MountedWing(meshcase, solid, basis, 1.0e-5)

    root, full = model(c, None)
    mesh, cut = model(c, folder)
    assert mesh.indices.min() == -1
    assert_array_equal(root.points[mesh.node_ids], mesh.points)
    assert_allclose(cut.ballast_kg, full.ballast_kg)
    assert_allclose(cut.K[:2, :2], full.K[:2, :2])
    assert_allclose(cut.C[:2, :2], full.C[:2, :2])
    assert cut.dry_mass_kg < full.dry_mass_kg
    # Independently integrate removed material in physical coordinates.
    material = clamped_wing(c, root)
    compact = clamped_wing(c, mesh)

    def inertia(solid):
        u = np.zeros((len(solid.points), 3, 2))
        u[:, 2, 0] = -c.chord_m / 2
        u[:, 0, 1] = solid.points[:, 2]
        u[:, 2, 1] = c.chord_m * c.mount["x_ea"] - solid.points[:, 0]
        x = u.reshape(-1, 2)
        return x.T @ (solid.M @ x)

    diff = inertia(material) - inertia(compact)
    assert_allclose(full.dry_M[:2, :2] - cut.dry_M[:2, :2], diff, atol=1e-17)
    assert full.dry_mass_kg - cut.dry_mass_kg == pytest.approx(material.mass - compact.mass)
    _, other = model(replace(c, mount=dict(c.mount, mass_reference="current")), folder)
    assert_allclose(other.dry_M[:2, :2], full.dry_M[:2, :2])
    assert other.ballast_kg > full.ballast_kg
    assert_allclose(cut.strips(mesh, c.rho_kg_m3).H[:, :2], np.tile([1, 0], (9, 1)), atol=1e-11)
    assert_allclose(cut.strips(mesh, c.rho_kg_m3).P[:, :2], np.tile([0, 1], (9, 1)), atol=1e-11)
    with pytest.raises(ValueError, match="mass_reference"):
        Mount(**dict(c.mount, mass_reference="empty"))


def test_only_verified_incidence_change_allowed(specimen):
    folder, c, config = specimen
    for q in [
        replace(c, chord_m=0.081),
        replace(c, span_m=0.158),
        replace(c, thickness_ratio=0.13),
    ]:
        with pytest.raises(ValueError, match="geometry"):
            build_wing(q, folder)
    _, modes, frequency, mass, _, _, _ = dry_model(
        dict(config, alpha_deg=5.0, mount=None), design=folder
    )
    assert abs(modes.H[0]).max() < 1.0e-12
    assert np.all(frequency > 0) and mass > 0
    with np.load(folder / "binary.npz") as f:
        data = dict(f)
    data["points"][0, 0] += 1.0e-5
    np.savez(folder / "binary.npz", **data)
    with pytest.raises(ValueError, match="geometry"):
        build_wing(c, folder)


def test_dry_pockets_need_clamping_and_fixture_uses_solid_envelope(specimen):
    folder, c, config = specimen
    empty = dict(
        name="gap", cells=[[2, 3, 1], [4, 5, 3]], rho_kg_m3=1.2, sound_m_s=343, filled=False
    )
    options = dict(config, wall="sharp", displaced_mass=False)
    clamped = dict(options, mount=None, pockets=[empty])
    _, _, freq, mass, *_ = dry_model(clamped)
    # Loading the same hole at a different incidence by original cell IDs
    # gives the same clamped dry mass and frequency as carving it explicitly.
    _, _, cut_freq, cut_mass, *_ = dry_model(clamped, design=folder)
    assert_allclose(freq, cut_freq, rtol=1e-9)
    assert cut_mass == pytest.approx(mass)
    with pytest.raises(ValueError, match="clamped"):
        dry_model(dict(options, pockets=[empty]), design=folder)
    with pytest.raises(ValueError, match="chamber"):
        dry_model(dict(clamped, pockets=[dict(empty, filled=True)]))
    info = {}
    _, _, _, assembled, *_ = dry_model(options, design=folder, metadata=info)
    full = clamped_wing(c, c.structural_geometry)
    target = c.mount["mass_ratio"] * np.pi * c.rho_kg_m3 * (c.chord_m / 2) ** 2 * c.span_m
    assert info["ballast_kg"] == pytest.approx(target - full.mass)
    assert assembled == pytest.approx(info["ballast_kg"] + cut_mass)


def test_same_cut_and_mass_in_vortex_and_screen(specimen, tmp_path):
    folder, c, config = specimen
    path = tmp_path / "spring.json"
    save_json(path, config)
    output = tmp_path / "report.json"
    assert (
        main(
            [
                "screen",
                str(path),
                "--design",
                str(folder),
                "--min-speed",
                "2",
                "--max-speed",
                "20",
                "--samples",
                "40",
                "--out",
                str(output),
            ]
        )
        == 0
    )
    r = json.loads(output.read_text())
    assert r["design_sha256"] == sha256(folder / "binary.npz")
    assert r["retained_cells"] == 184
    assert r["dry_mass_kg"] == pytest.approx(r["solid_mass_kg"] + r["ballast_kg"])
    assert r["dry_mass_kg"] == pytest.approx(r["rig"]["mass_kg"])
    assert r["crossings"]
    cfg = dict(
        kind="vortex",
        wing=config,
        panels=[4, 8],
        wake_chords=15,
        mirror_root=False,
        speed_m_s="neutral",
        neutral_guess=[11, 65],
        duration_s=0.6,
        snapshots=9,
        incidence_deg=0.01,
    )
    v = execute(cfg, tmp_path / "run", design=folder)
    info = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert info["design_sha256"] == r["design_sha256"]
    assert_allclose(info["dry_frequencies_Hz"], r["dry_frequencies_Hz"], rtol=1.0e-9)
    assert info["structural_mass_kg"] == pytest.approx(r["dry_mass_kg"])
    assert v["decay_to_growth_below_divergence"] and v["max_scaled_projection_error"] < 1.0e-10
    with pytest.raises(ValueError, match="nested wing"):
        execute(dict(cfg, wing=None), tmp_path / "bad", design=folder)


@pytest.mark.astra
def test_same_design_in_moving_fluid(specimen, tmp_path):
    pytest.importorskip("astra_les")
    folder, c, case = specimen
    case.update(
        steps=14, ramp_steps=6, snapshots=3, threads=1, cells_per_chord=8, checkpoint_every=0
    )
    execute(case, tmp_path / "flow", design=folder)
    meta = json.loads((tmp_path / "flow" / "metadata.json").read_text())
    _, _, freq, mass, _, _, _ = dry_model(case, design=folder)
    assert meta["design_sha256"] == sha256(folder / "binary.npz")
    assert meta["rig"]["mass_reference"] == "uncut"
    assert mass == pytest.approx(meta["total_dry_mass_kg"])
    # Diffuse projection changes modal inertia. Real dry mass is invariant.
    assert len(freq) == len(meta["mounted_frequencies_Hz"])

    from terra.viewer import _link_designs, model

    np.savez(folder / "evolution.npz", density=[])
    seed = dict(design=True, kind="wing-design", fields=[])
    target = model(tmp_path / "flow")
    _link_designs([folder, tmp_path / "flow"], [seed, target])
    assert target["designCase"] == 0 and seed["flowCase"] == 1
    archive = tmp_path / "flow" / "fields.npz"
    with np.load(archive) as f:
        saved = dict(f)
    saved["points"][0, 0] += 1.0e-7
    np.savez(archive, **saved)
    with pytest.raises(ValueError, match="different compact meshes"):
        _link_designs([folder, tmp_path / "flow"], [seed, target])
