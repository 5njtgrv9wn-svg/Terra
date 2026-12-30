"""Synthetic clamped-wing load histories. No fluid solver or external study files."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.brace import _deficit, _proposals, _prune, main, search
from terra.cli import execute
from terra.layup import clamped_wing
from terra.mesh import compact_mesh, skin
from terra.output import save_json, sha256
from terra.panel_audit import PanelAudit, audit
from terra.profile import sharp_skin, wall_archive
from terra.wing import WingCase
from terra.wing_clearance import retained


def read(path):
    return json.loads(path.read_text())


def specimen(tmp_path, *, startup=True, hollow=False, panels=0, harmonic=False):
    """The first snapshot may carry a large pressure load excluded from design."""
    cfg = read(Path(__file__).parents[1] / "cases/wing-sharp.json")
    count = 81 if harmonic else 3
    cfg.update(
        shape=[5, 5, 4],
        steps=81 if harmonic else 9,
        ramp_steps=2,
        snapshots=count,
        wake_interval=0,
        skin_panels=panels,
        modes=0,
    )
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    full = c.structural_geometry
    mask = skin(full.shape) if hollow else np.ones(len(full.cells), bool)
    m = compact_mesh(full, np.unique(full.cells[mask]), np.flatnonzero(mask))
    model = PanelAudit(m, sharp_skin(m, c), clamped_wing(c, m))
    step = np.linspace(1, c.steps, count, dtype=int)
    force = np.zeros((count, *m.points.shape))
    force[:, m.indices[2, -1, -1], 2] = 0.01
    if startup:
        force[0] = 1200 * model.unit_load
    design = dict(
        kind="wing-design",
        first_step=5,
        design=dict(volume_fraction=0.84, iterations=2, filter_radius_m=0.005),
    )
    if harmonic:
        design.update(first_step=1, response_Hz=1 / (20 * c.dt))
        force[:, m.indices[2, -1, -1], 2] = 0.01 * np.sin(step * np.pi / 10)
    source = tmp_path / "source"
    source.mkdir()
    save_json(source / "case.json", cfg)
    save_json(source / "status.json", dict(status="complete", samples=c.steps))
    save_json(source / "metadata.json", dict(rayleigh_s=1e-5))
    np.savez(
        source / "fields.npz",
        node_ids=m.node_ids,
        cell_ids=m.cell_ids,
        points=m.points,
        cells=m.cells,
        faces=model.surface.faces,
        material_ids=np.array([mat.id for mat in model.solid.materials]),
        step=step,
        force=force,
        u=np.zeros_like(force),
        **wall_archive(model.surface),
    )
    return source, design, model


def test_regrowth_uses_all_snapshots_and_preserves_real_budget(tmp_path):
    source, design, base = specimen(tmp_path)
    out = tmp_path / "search"
    design["ribs"] = [2]
    report = search(
        source, design, out, trials=3, min_separation=0.999, pressure_Pa=1, replace_webs=True
    )
    assert report["status"] == "selected"
    initial, *others = report["trials"]
    assert design["ribs"] == [2] and initial["ribs"] == []
    assert initial["static"]["minimum"]["step"] == 1
    assert initial["uniform"]["minimum"]["ratio"] >= 0.999 > initial["ratio"]
    assert all(x["design_loads"] == 2 for x in report["trials"])
    best = report["selected"]
    winner = out / best["folder"]
    assert best["objective"] == min(x["compliance_J"] for x in others if x["passed"])
    selected = read(out / "selected.json")
    assert selected["design"] == design["design"]
    assert selected == read(winner / "case.json")
    assert selected["ribs"] or selected["spars"]
    with np.load(out / initial["folder"] / "binary.npz") as data:
        previous = data["cell_ids"]
    with np.load(winner / "binary.npz") as data:
        after = data["cell_ids"]
        change = best["change_from_first"]
        restored = np.setdiff1d(after, previous)
        removed = np.setdiff1d(previous, after)
        assert len(restored) > 0 and len(removed) > 0
        np.testing.assert_array_equal(restored, change["restored_cell_ids"])
        np.testing.assert_array_equal(removed, change["removed_cell_ids"])
        assert data["volume"].sum() / base.solid.volumes.sum() <= 0.84 + 1e-10
        assert base.solid.volumes[restored].sum() == pytest.approx(change["restored_m3"])
        energy = data["energy_density_by_case"].mean(axis=0) * data["volume"]
        actual = energy[np.isin(after, restored)].sum() / energy.sum()
        assert actual > 0 and actual == pytest.approx(change["restored_energy_share"])
    replay = audit(source, winner, pressure_Pa=1)
    assert replay["static"]["minimum"]["ratio"] >= 0.999
    assert len(replay["snapshots"]) == 3
    critical = best["under_initial_critical_loads"]["static"]
    assert critical["step"] == 1
    assert critical["peak_restored_cell_id"] in restored
    assert 0 < critical["restored_energy_share"] < 1
    assert critical["minimum"]["ratio"] == pytest.approx(replay["snapshots"][0]["static"]["ratio"])
    # Independent element-force and nodal work check with the known startup
    # pressure. The report integrates cell energy at the volume quadrature.
    cfg = read(source / "case.json")
    cfg.pop("kind")
    c = WingCase(**cfg)
    with np.load(winner / "binary.npz") as data:
        mesh = compact_mesh(c.structural_geometry, data["node_ids"], data["cell_ids"])
    solid = clamped_wing(c, mesh)
    force = 1200 * base.unit_load[mesh.node_ids]
    u = solid.static(force)
    work = 0.5 * np.sum(u[mesh.cells] * solid.element_forces(u).elastic, axis=(1, 2))
    assert work.sum() == pytest.approx(0.5 * np.sum(u * force), rel=1e-8)
    assert work[np.isin(mesh.cell_ids, restored)].sum() == pytest.approx(
        critical["restored_energy_J"], rel=1e-8
    )
    # The selected case is a normal wing-design input. No private warm start.
    execute(selected, tmp_path / "again", source=source)
    with np.load(tmp_path / "again" / "binary.npz") as data:
        np.testing.assert_array_equal(after, data["cell_ids"])


def test_pressure_only_rejection_and_budget_exhaustion(tmp_path):
    source, design, _ = specimen(tmp_path, startup=False)
    path, out = tmp_path / "design.json", tmp_path / "limited"
    save_json(path, design)
    args = [
        str(source),
        str(path),
        "--out",
        str(out),
        "--trials",
        "1",
        "--pressure-pa",
        "20000",
        "--min-separation",
        "0",
    ]
    assert main(args) == 1
    report = read(out / "report.json")
    assert report["status"] == "no_feasible_cut_found"
    assert report["stop"] == "trial_limit" and report["pending_layouts"] > 0
    assert not (out / "selected.json").exists() and report["selected"] is None
    trial = report["trials"][0]
    assert trial["static"]["minimum"]["ratio"] > 0 > trial["ratio"]
    marker = sha256(out / "report.json")
    with pytest.raises(SystemExit):
        main(args)
    assert marker == sha256(out / "report.json")


def test_compact_source_preserves_fixed_web_and_has_no_phantom_chamber(tmp_path):
    source, design, _ = specimen(tmp_path, hollow=True, startup=False)
    design["spars"] = [3]
    out = tmp_path / "fixed"
    result = search(source, design, out, trials=3, min_separation=0.5)
    assert not result["source_full_envelope"]
    assert result["stop"] == "no_more_proposals"
    assert result["pressure_basis"] == "freestream_dynamic_pressure"
    assert len(result["trials"]) == 1
    assert result["trials"][0]["change"]["restored_m3"] > 0
    assert read(out / "selected.json")["spars"] == [3]


def test_web_coverage_excludes_chambers_and_accounts_for_overlap():
    shape = (6, 7, 5)
    volume = np.ones(np.prod(shape))
    void = np.zeros(shape, bool)
    void[2, 3, 2] = True
    wall = np.zeros(shape, bool)
    wall[1:4, 2:5, 1:4] = True
    wall &= ~void
    void, wall = void.ravel(), wall.ravel()
    active = skin(shape) | wall
    loss = np.ones((7, 8))
    budget = (retained(shape, [3]) | wall).mean()
    options, rejected = _proposals(
        ((), ()), shape, wall, void, volume, budget, active, active.astype(float), loss
    )
    assert rejected["chamber"] == 2
    assert rejected["volume"] > 0
    assert ((3,), ()) in [o["layout"] for o in options]
    for item in options:
        mask = retained(shape, *item["layout"]) | wall
        assert not (mask & void).any()
        assert item["protected_fraction"] <= budget
        assert item["added_protected_fraction"] == pytest.approx((mask & ~active).mean())
    remove = _prune(((1, 2, 3), ()), ((1,), ()), shape, np.zeros_like(wall), volume, loss)
    assert remove[0]["index"] == 2 and remove[0]["exposed_share"] == 0
    assert all(o["index"] != 1 for o in remove)


def test_profile_shortfall_projects_to_actual_columns(tmp_path):
    _, _, model = specimen(tmp_path, panels=64, hollow=True)
    u = np.zeros_like(model.mesh.points)
    angle = np.deg2rad(5)
    u[model.mesh.indices[-2, 2, -1]] = 0.005 * np.array([np.sin(angle), 0, np.cos(angle)])
    assert model.guard.ratios(u).min() == 1
    assert model.minimum(u)["kind"] == "profile"
    loss = _deficit(model, u, 0.95)
    assert loss[-2, 2] > 0 and not np.delete(loss, 2, axis=1).any()


def test_harmonic_objective_keeps_static_checks(tmp_path):
    source, design, _ = specimen(tmp_path, harmonic=True, startup=False)
    out = tmp_path / "dynamic"
    report = search(source, design, out, trials=1, min_separation=0.5)
    assert report["objective"] == "harmonic_cut_tip_m" and report["source_snapshots"] == 81
    winner = out / report["selected"]["folder"]
    harmonic = read(winner / "summary.json")["harmonic"]
    assert report["selected"]["objective"] == harmonic["cut_tip_m"] > 0
    assert read(winner / "screen.json")["method"] == "full_linear_static"


def test_invalid_policy_and_controls_do_not_launch_search(tmp_path):
    source, design, _ = specimen(tmp_path)
    out = tmp_path / "invalid"
    for kw in (
        dict(trials=True),
        dict(trials=0),
        dict(min_separation=1.01),
        dict(pressure_Pa=0),
        dict(pressure_Pa=np.inf),
        dict(replace_webs="yes"),
    ):
        with pytest.raises(ValueError):
            search(source, design, out, **kw)
    for bad in (
        dict(kind="wing"),
        dict(ribs=[1, 1]),
        dict(first_step=10),
        dict(design=dict(design["design"], boundary="audit")),
        dict(design=dict(design["design"], volume_fraction=0.01)),
    ):
        with pytest.raises(ValueError):
            search(source, {**design, **bad}, out)
    save_json(source / "status.json", dict(status="failed"))
    with pytest.raises(ValueError, match="completed"):
        search(source, design, out)
    assert not out.exists()


def test_unverified_case_never_promoted(tmp_path):
    source, design, _ = specimen(tmp_path, startup=False)
    out = tmp_path / "stale"

    def changed(row):
        # A modified input cannot stand in for the tested support layout.
        save_json(out / row["folder"] / "case.json", dict(design, ribs=[2]))

    with pytest.raises(ValueError, match="changed"):
        search(source, design, out, trials=1, min_separation=0.5, progress=changed)
    assert not (out / "selected.json").exists()
    assert read(out / "report.json")["status"] == "failed"


def test_physical_projection_rejection_leaves_prior_pass_eligible(tmp_path, monkeypatch):
    source, design, _ = specimen(tmp_path)
    out = tmp_path / "projection"

    def reject_one(config, folder, **kw):
        if folder.name == "trial-002":
            raise ValueError("physical cut has a non-manifold edge or vertex")
        return execute(config, folder, **kw)

    monkeypatch.setattr("terra.brace.execute", reject_one)
    result = search(source, design, out, trials=3, min_separation=0.999, pressure_Pa=1)
    assert "non-manifold" in result["trials"][2]["rejection"]
    assert result["selected"]["trial"] == 1


def test_support_history_binds_checked_inputs_to_the_new_flow(tmp_path):
    from tools.enclosed_study import selection

    source, design, _ = specimen(tmp_path)
    folder = tmp_path / "search"
    search(source, design, folder, trials=3, min_separation=0.999, pressure_Pa=1)
    winner, report = selection(folder, source)
    assert sha256(winner / "case.json") == sha256(folder / "selected.json")
    path = folder / "report.json"
    original = path.read_bytes()
    report["selected"]["trial"] += 1
    save_json(path, report)
    with pytest.raises(ValueError, match="winning trial"):
        selection(folder, source)
    path.write_bytes(original)
    for p in (source / "fields.npz", folder / "selected.json", winner / "binary.npz"):
        contents = p.read_bytes()
        p.write_bytes(contents + b"\n")
        with pytest.raises(ValueError, match="checksum"):
            selection(folder, source)
        p.write_bytes(contents)
