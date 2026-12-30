"""Physical mass controls with analytical bars and synthetic loads. No flow is launched."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra.brace import search
from terra.cli import execute
from terra.design import DesignControls, _binary
from terra.harmonic_design import Excitation
from terra.layup import clamped_wing
from terra.manifold import project
from terra.materials import get_material
from terra.mesh import block, compact_mesh
from terra.output import save_json
from terra.panel_audit import audit
from terra.profile import sharp_skin, wall_archive
from terra.solid import Material, Solid
from terra.solid_archive import archive_solid, material_arrays
from terra.topology import Topology
from terra.wing import WingCase, build_wing


def bar(masses=(1, 4)):
    # Equal stiffness, unit cross section, unit length per cell, full end load.
    n = len(masses)
    m = block((n, 1, 1), (n, 1, 1))
    materials = [Material.isotropic(1e6, 0, rho) for rho in masses]
    s = Solid(m.points, m.cells, materials, m.nodes("x-"))
    p = np.zeros_like(m.points)
    p[m.nodes("x+"), 0] = 0.25
    return s, p


@pytest.mark.parametrize("kw", [dict(mass_fraction=0.5), dict(mass_limit_kg=2.5)])
def test_exact_two_cell_oc_and_harmonic(kw):
    s, p = bar()
    volume = Topology(s, 0.5, 0.5, move=1)
    volume.step(p)
    assert_allclose(volume.density, [0.5, 0.5])
    opt = Topology(s, filter_radius=0.5, move=1, **kw)
    # Equal axial force and area give equal dC/dx at x1=x2. The OC ratio
    # therefore equals sqrt(rho2/rho1)=2 with x1+4*x2=2.5 kg.
    r = opt.step(p)
    assert_allclose(opt.density, [5 / 6, 5 / 12], rtol=1e-10)
    assert r["next_volume_fraction"] == pytest.approx(0.625)
    assert r["next_mass_kg"] == pytest.approx(2.5)
    assert r["added_mass_kg"] == pytest.approx(1 / 3)
    assert r["removed_mass_kg"] == pytest.approx(1 / 3)
    assert opt.evaluate(p)["mass_fraction"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="initial density exceeds mass"):
        opt.seed([0.2, 0.6])
    opt.seed()
    # Subtracting displaced inertia in dynamics cannot lower dry mass cost.
    d = Excitation(p, p, 2, 0.0002, displaced_density=0.6)
    rec = d.step(opt)
    assert rec["harmonic_next_tip_m"] < rec["harmonic_tip_m"]
    assert opt.density[0] > 0.5
    assert opt.density @ [1, 4] == pytest.approx(2.5)
    assert rec["next_mass_fraction"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        dict(volume_fraction=0.7, mass_fraction=0.8),
        dict(mass_limit_kg=2, mass_fraction=0.1),
        dict(mass_fraction=True),
        dict(mass_fraction=1.1),
        dict(mass_fraction=0),
        dict(mass_limit_kg=-0.3),
        dict(mass_limit_kg=np.nan),
        dict(mass_limit_kg=np.inf),
    ],
)
def test_exactly_one_valid_budget(bad):
    with pytest.raises(ValueError, match="mass_"):
        DesignControls(iterations=1, filter_radius_m=1, **bad)


def test_fixed_void_floor_and_impossible_bridges():
    s, _ = bar([1, 4, 200, 1])
    opt = Topology(
        s, filter_radius=0.5, mass_limit_kg=3, solid=np.arange(4) == 0, void=np.arange(4) == 2
    )
    assert opt.budget.reference == pytest.approx(6)
    assert_allclose(opt.budget.weights, [1, 4, 0, 1])
    assert_allclose(opt.density, [1, 0.4, 0, 0.4])
    assert opt.model().mass > 3  # fictitious mass at the stiffness floor
    assert opt.density @ opt.budget.weights == pytest.approx(3)
    ends = np.array([1, 0, 0, 1], bool)
    with pytest.raises(ValueError, match="protected solid.*2 kg.*reference"):
        Topology(s, filter_radius=0.5, mass_limit_kg=1.9, solid=ends)
    constrained = Topology(s, filter_radius=0.5, mass_limit_kg=10, solid=ends)
    with pytest.raises(ValueError, match="support paths.*206 kg"):
        _binary(constrained)


def test_manifold_caps_already_closed_mass_and_repair():
    s, _ = bar([1, 1, 10, 1])
    opt = Topology(s, filter_radius=0.5, mass_limit_kg=3, solid=np.arange(4) == 0)
    initial = opt.cut(np.ones(4, bool))
    for mode in ("audit", "require"):
        with pytest.raises(ValueError, match="mass budget"):
            project(opt, initial, boundary=mode)
    cut, r = project(opt, initial)
    assert r["after"]["manifold"]
    assert_array_equal(cut.cells, [0, 1])
    assert cut.solid.mass == pytest.approx(2)
    assert project(opt, cut)[0] is cut


def test_export_preserves_each_compact_cell_in_kg(tmp_path):
    mesh = block((0.16, 0.04, 0.04), (8, 2, 2))
    force = np.zeros_like(mesh.points)
    force[mesh.nodes("x+"), 2] = -0.2
    ids = np.where(np.arange(len(mesh.cells)) % 2, "al-6061-t6", "im7-8552")
    axes = np.tile(np.eye(3), (len(ids), 1, 1))
    axes[::2] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    masses = 0.02**3 * np.array([get_material(k).density for k in ids])
    path = tmp_path / "input.npz"
    np.savez(
        path,
        points=mesh.points,
        cells=mesh.cells,
        loads=force,
        fixed=mesh.nodes("x-"),
        material_ids=ids,
        orientations=axes,
    )
    limit = 0.8 * masses.sum()
    d = dict(mass_limit_kg=float(limit), filter_radius_m=0.03, iterations=3)
    out = tmp_path / "result"
    r = execute(dict(kind="solid-design", geometry="npz", design=d), out, source=path)
    assert r["mass_budget"]["protected_mass_fraction"] == pytest.approx(0.25)
    assert r["mass_budget"]["reference_mass_kg"] == pytest.approx(masses.sum())
    with np.load(out / "evolution.npz") as h, np.load(out / "binary.npz") as z:
        assert_allclose(h["cell_mass_kg"], masses)
        assert_allclose(h["density"] @ masses, limit)
        dm = np.diff(h["density"], axis=0) * masses
        assert np.maximum(dm, 0).sum() == pytest.approx(r["added_mass_kg"])
        assert np.maximum(-dm, 0).sum() == pytest.approx(r["removed_mass_kg"])
        keep = z["cell_ids"]
        assert_array_equal(z["orientations"], axes[keep])
        assert_array_equal(z["material_ids"], ids[keep])
        measured = masses[keep].sum()
        assert measured <= limit * (1 + 1e-10)
        assert archive_solid(z).mass == pytest.approx(measured)
        assert r["binary_mass_kg"] == pytest.approx(measured)
        assert r["binary_mass_headroom_kg"] == pytest.approx(limit - measured)


def layered_source(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / "cases/wing-sharp.json").read_text())
    skin = dict(material="t300-weave", angle_deg=-30.0)
    core = dict(material="nomex-eca-r-48", angle_deg=90.0)
    cfg.update(
        shape=[5, 5, 4],
        steps=9,
        snapshots=3,
        ramp_steps=2,
        modes=0,
        wake_interval=0,
        material=[skin, core, core, skin],
    )
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    full = c.structural_geometry
    m = compact_mesh(full, np.arange(len(full.points)), np.arange(len(full.cells)))
    surface = sharp_skin(m, c)
    solid = clamped_wing(c, m)
    f = np.zeros((3, *m.points.shape))
    f[:, m.indices[2, -1, -1], 2] = (0.01, 0.02, 0.015)
    folder = tmp_path / "loads"
    folder.mkdir()
    save_json(folder / "case.json", cfg)
    save_json(folder / "status.json", dict(status="complete", samples=c.steps))
    save_json(folder / "metadata.json", dict(restart_step=0))
    np.savez(
        folder / "fields.npz",
        points=m.points,
        cells=m.cells,
        node_ids=m.node_ids,
        cell_ids=m.cell_ids,
        faces=surface.faces,
        step=[1, 5, 9],
        u=np.zeros_like(f),
        force=f,
        **material_arrays(solid),
        **wall_archive(surface),
    )
    options = asdict(DesignControls(mass_fraction=0.99, filter_radius_m=0.005, iterations=2))
    return folder, cfg, c, solid, dict(kind="wing-design", first_step=5, design=options)


def test_layered_brace_independent_panel_check_and_preflight(tmp_path):
    src, cfg, c, solid, design = layered_source(tmp_path)
    report = search(src, design, tmp_path / "trials", trials=1, min_separation=0.8, pressure_Pa=1)
    assert report["protected_fraction_basis"] == "reference_dry_mass"
    assert report["reference_mass_kg"] == pytest.approx(solid.mass)
    selected = report["selected"]
    cut = tmp_path / "trials" / selected["folder"]
    compact, _, _ = build_wing(c, cut)
    measured = clamped_wing(c, compact).mass
    assert 0 < measured <= 0.99 * solid.mass
    assert "mass_budget" not in audit(src)
    result = audit(src, cut)
    assert result["binary_mass_kg"] == pytest.approx(measured)
    assert result["binary_mass_fraction"] == pytest.approx(selected["mass_fraction"])
    bad = dict(design, design=dict(design["design"], mass_fraction=0.5))
    with pytest.raises(ValueError, match="protected solid.*mass budget.*kg"):
        execute(dict(kind="wing-evolution", wing=cfg, design=bad, cycles=1), tmp_path / "bad")
    assert not (tmp_path / "bad" / "flow-000").exists()


def test_wrong_budget_or_unverified_mass_rejected_in_build_and_panel(tmp_path):
    src, _, c, _, design = layered_source(tmp_path)
    folder = tmp_path / "cut"
    execute(design, folder, source=src)

    def reject(match):
        with pytest.raises(ValueError, match=match):
            build_wing(c, folder)
        with pytest.raises(ValueError, match=match):
            audit(src, folder)

    case = folder / "case.json"
    meta = folder / "metadata.json"
    original = json.loads(meta.read_text())
    save_json(meta, dict(original, mass_budget=None))
    reject("mass budgets disagree")
    for key in (
        "reference_mass_kg",
        "mass_limit_kg",
        "protected_mass_kg",
        "protected_mass_fraction",
        "parameter",
    ):
        wrong = dict(original, mass_budget=dict(original["mass_budget"], **{key: 0}))
        save_json(meta, wrong)
        reject("mass budgets disagree")
    save_json(meta, original)
    for change in (dict(volume_fraction=1), dict(mass_limit_kg=1), dict(mass_fraction=None)):
        save_json(case, dict(design, design=dict(design["design"], **change)))
        reject("exactly one")
    # Simulate a geometry-only input with an understated cap and a fabricated
    # volume field. Both readers remeasure physical masses from geometry.
    save_json(meta, {})
    save_json(case, dict(design, design=dict(design["design"], mass_fraction=0.5)))
    with np.load(folder / "binary.npz") as z:
        forged = dict(z)
    forged["volume"] *= 0.001
    np.savez(folder / "binary.npz", **forged)
    reject("physical mass budget")


@pytest.mark.parametrize("mass", [True, False])
def test_cycle_and_independent_audit_with_synthetic_replay(monkeypatch, tmp_path, mass):
    """Keep the real optimizer, seed, cut, static reevaluation and audit. Substitute dry load snapshots for FSI."""
    from terra.output import sha256
    from tools.evolution_audit import audit as inspect_cycles

    src, cfg, c, solid, d = layered_source(tmp_path)
    if not mass:
        d["design"] = dict(volume_fraction=0.85, filter_radius_m=0.005, iterations=2)
    source_file = src / "fields.npz"
    with np.load(source_file) as z:
        states = dict(z)
    forces = states["force"]
    energy = np.stack([solid.fields(solid.static(f)).energy_density for f in forces])
    np.savez(source_file, **states, volume=solid.volumes, energy_density=energy)
    save_json(src / "summary.json", dict(peak_tip_m=0))
    save_json(
        src / "metadata.json",
        dict(restart_step=0, structural_mass_kg=solid.mass, dry_clamped_first_Hz=1),
    )
    (src / "history.csv").write_text("synthetic source")

    def replay(case, folder, **kw):
        if case["kind"] != "wing":
            return execute(case, folder, **kw)
        m, _, s = build_wing(c, kw["design"])
        folder.mkdir()
        save_json(folder / "case.json", cfg)
        save_json(folder / "status.json", dict(status="complete", samples=c.steps))
        (folder / "history.csv").write_text("synthetic replay")
        save_json(
            folder / "metadata.json",
            dict(
                structural_mass_kg=s.mass,
                dry_clamped_first_Hz=1,
                design_sha256=sha256(kw["design"] / "binary.npz"),
            ),
        )
        np.savez(
            folder / "fields.npz",
            points=m.points,
            cells=m.cells,
            node_ids=m.node_ids,
            cell_ids=m.cell_ids,
            step=states["step"],
            force=forces[:, m.node_ids],
        )
        return dict.fromkeys(
            "peak_tip_m peak_twist_deg peak_stress_Pa stress_step stress_cell_id stress_samples snapshot_peak_stress_Pa max_ratio".split(),
            0,
        )

    monkeypatch.setattr("terra.cli.execute", replay)
    root = tmp_path / "evolution"
    execute(dict(kind="wing-evolution", wing=cfg, design=d, cycles=2), root, source=src)
    report, _ = inspect_cycles(root, src)
    assert len(report["cycles"]) == 2
    if mass:
        assert report["mass_budget"]["reference_mass_kg"] == pytest.approx(solid.mass)
        assert all(row["mass_fraction"] <= 0.99 + 1.0e-10 for row in report["cycles"])
        wrong = root / "summary.json"
        changed = json.loads(wrong.read_text())
        changed["history"][-1]["mass_fraction"] = 0.5
        save_json(wrong, changed)
        with pytest.raises(ValueError, match="mass budget"):
            inspect_cycles(root, src)
    else:
        assert report["volume_cap_m3"] == pytest.approx(solid.volumes.sum() * 0.85)
        assert all(row["volume_fraction"] <= 0.85 + 1.0e-10 for row in report["cycles"])


def test_declared_pocket_void_and_later_fill_use_different_masks(tmp_path):
    """A new gas region can occupy an already cut cell without lowering a past kg cap."""
    from terra import pockets
    from terra.mesh import skin

    _, cfg, _, solid, d = layered_source(tmp_path)
    cfg.pop("kind")
    cavity = dict(
        name="permanent", cells=[[1, 1, 1], [2, 2, 2]], filled=False, rho_kg_m3=1.2, sound_m_s=343
    )
    later = dict(name="added", cells=[[3, 3, 2], [4, 4, 3]], rho_kg_m3=990, sound_m_s=1500)
    raw = dict(cfg, pockets=[cavity])
    original = WingCase(**raw)
    after = WingCase(**dict(cfg, pockets=[cavity, later]))
    full = original.structural_geometry
    void, walls = pockets.masks(original)
    keep = ~pockets.masks(after)[0]
    ids = np.flatnonzero(keep)
    m = compact_mesh(full, np.unique(full.cells[ids]), ids)
    masses = solid.volumes * np.array([mat.density for mat in solid.materials])
    x = masses[ids].sum() / masses[~void].sum()
    d["design"]["mass_fraction"] = x
    opt = DesignControls(**d["design"]).optimizer(solid, skin(full.shape) | walls, void)
    assert opt.budget.reference == pytest.approx(masses[~void].sum())
    assert opt.budget.limit == pytest.approx(masses[ids].sum())
    assert opt.budget.weights[void].sum() == 0
    save_json(tmp_path / "case.json", d)
    save_json(tmp_path / "metadata.json", dict(case=raw, **opt.budget.mass_record(opt.solid)))
    np.savez(
        tmp_path / "binary.npz",
        points=m.points,
        cells=m.cells,
        cell_ids=m.cell_ids,
        node_ids=m.node_ids,
        protected=opt.solid[ids],
    )
    result, _, _ = build_wing(after, tmp_path)
    assert_array_equal(result.cell_ids, ids)
    heavier = WingCase(**dict(raw, material="al-6061-t6"))
    with pytest.raises(ValueError, match="physical mass budget"):
        build_wing(heavier, tmp_path)


def test_published_cohort_against_geometric_extrusion():
    """Reconstruct protected and dry masses without a flow solver or an FE solve."""
    from tools.mass_budget import _recipe, _volumes

    root = Path(__file__).resolve().parents[1]
    case = json.loads((root / "cases/wing-composite.json").read_text())
    case.pop("kind")
    wing = WingCase(**case)
    mesh = wing.structural_geometry
    row = json.loads((root / "docs/studies/mass-budget.json").read_text())
    v = _volumes(mesh.points, mesh.cells)
    rho = np.tile(
        [get_material(layer["material"]).density for layer in wing.material],
        wing.shape[0] * wing.shape[1],
    )
    m = v * rho
    ijk = np.indices(wing.shape).reshape(3, -1).T
    protected = ((ijk == 0) | (ijk == np.array(wing.shape) - 1)).any(axis=1)
    envelope = row["envelope"]
    assert m.sum() == pytest.approx(envelope["mass_kg"])
    assert m[protected].sum() == pytest.approx(envelope["protected_mass_kg"])
    assert_allclose(rho[~protected], 48.0)
    ratio = row["cuts"]
    for name, cut in ratio.items():
        assert cut["input"] == _recipe(name)
        assert cut["mass_kg"] == pytest.approx(
            m.sum() - (1 - cut["volume_fraction"]) * v.sum() * 48.0
        )
        assert cut["compliance_J"] == pytest.approx(np.mean(cut["case_compliance_J"]), abs=0)
    assert ratio["mass"]["mass_fraction"] <= 0.97
    assert ratio["volume"]["volume_fraction"] <= 0.68
    assert row["extra_original_cell_ids_in_volume"] == []
    more = row["extra_original_cell_ids_in_mass"]
    assert not protected[more].any()
    assert m[more].sum() == pytest.approx(ratio["mass"]["mass_kg"] - ratio["volume"]["mass_kg"])
