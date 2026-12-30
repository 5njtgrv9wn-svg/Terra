"""Sealed loads, multiple clocks, volume conservation and physical cuts."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra import pockets
from terra.cli import execute
from terra.coupling import Controls, ConvergenceError, Coupled
from terra.mesh import skin
from terra.solid import Newmark
from terra.study import estimate
from terra.wing import WingCase, build_wing
from tools.pocket_check import check, inputs


def test_monolithic_reference():
    result = check(5)
    assert result["max_scaled_reference_residual"] < 1e-11
    assert max(result["relative_l2"].values()) < 1e-8
    assert result["max_relative_energy_error"] < 1e-10
    assert result["max_mass_error_m3"] < 1e-21
    assert all(r["ratio"] <= 1 for r in result["trace"])


def test_matching_pressure_domains_and_dry_control():
    c = WingCase(**inputs())
    mesh, _, solid = build_wing(c)
    full = build_wing(replace(c, pockets=()))[2]
    fluid = pockets.regions(c, mesh)
    void, wall = pockets.masks(c)
    assert not (void & wall).any()
    assert not (void & skin(c.shape)).any()
    assert_array_equal(mesh.cell_ids, np.flatnonzero(~void))
    assert_allclose(sum(r.flow.volume for r in fluid) + solid.volumes.sum(), full.volumes.sum())
    assert_array_equal(mesh.points, c.structural_geometry.points[mesh.node_ids])
    for r in fluid:
        assert_array_equal(r.flow.points[r.flow.wet_faces], mesh.points[r.surface.faces])
        load = pockets.force(r)
        assert_allclose(load.sum(axis=0), 0, atol=1e-15)
        assert_allclose(np.cross(mesh.points, load).sum(axis=0), 0, atol=1e-15)
        # A uniform dilation does p dV = 3pV of pressure work per unit dilation.
        assert_allclose(np.sum(mesh.points * load), 3 * r.flow.mean_pressure * r.flow.volume)
    dry = replace(c, pockets=[replace(p, filled=False, initial_Pa=0) for p in c.pockets])
    empty = build_wing(dry)[0]
    assert_array_equal(empty.cell_ids, mesh.cell_ids)
    assert pockets.regions(dry, empty) == ()
    with pytest.raises(ValueError, match="preserve"):
        pockets.validate_cut(c, np.arange(len(full.cells)))
    with pytest.raises(ValueError, match="preserve"):
        pockets.validate_cut(c, np.flatnonzero(~void & ~wall))


@pytest.mark.parametrize(
    "patch",
    [
        dict(name="outer"),
        dict(name="aft"),
        dict(name="../evil"),
        dict(name="MixedCase"),
        dict(cells=[[2, 3], [3, 4]]),
        dict(cells=[[0, 1, 1], [2, 3, 2]]),
        dict(cells=[[1, 1, 1], [4, 4, 3]]),
        dict(cells=[[1, 1, 1], [2, 2, 4]]),
        dict(cells=[[True, 1, 1], [2, 2, 2]]),
        dict(rho_kg_m3=0),
        dict(sound_m_s=np.nan),
        dict(filled=False),
        dict(initial_Pa=2e6),
        dict(extra="bad"),
    ],
)
def test_physical_region_input(patch):
    data = inputs()
    data["pockets"][0].update(patch)
    with pytest.raises(ValueError, match="pocket|cell|pressure|skin"):
        WingCase(**data)


@pytest.mark.parametrize(
    "patch",
    [
        dict(mount={}, modes=3),
        dict(mechanics="finite"),
        dict(wall="diffuse"),
        dict(material=None),
    ],
)
def test_incompatible_wing(patch):
    with pytest.raises(ValueError, match="pockets"):
        WingCase(**dict(inputs(), **patch))


def test_sizing_and_compatible_pilot(tmp_path):
    cfg = dict(inputs(), kind="wing", checkpoint_every=2)
    sizing = estimate(cfg)
    assert sizing["structural_cells"] == 124
    assert sizing["pocket_cells"] == 20
    assert sizing["pocket_nodes"] == 63
    assert sizing["pocket_checkpoint_bytes"] == 63 * 24
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    (tmp_path / "status.json").write_text('{"status":"complete","samples":1,"elapsed_s":0.5}')
    assert estimate(cfg, tmp_path)["projected_wall_s"] == cfg["steps"] * 0.5
    with pytest.raises(ValueError, match="pilot"):
        estimate(dict(cfg, pockets=[]), tmp_path)


def test_failed_step_leaves_all_chambers_and_clock_unchanged():
    c = WingCase(**inputs())
    mesh, _, solid = build_wing(c)
    inner = pockets.regions(c, mesh)
    dyn = Newmark(solid, c.dt)
    old = dyn.initial(force=sum(pockets.force(r) for r in inner))
    coupled = Coupled(dyn, old, inner, controls=Controls(max_iter=2, rtol=1e-11))
    before = pockets.checkpoint(inner)
    with pytest.raises(ConvergenceError):
        coupled.advance()
    after = pockets.checkpoint(inner)
    for key in before:
        assert_array_equal(before[key], after[key])
    assert coupled.step == 0 and coupled.state is old
    for r in inner:
        with pytest.raises(RuntimeError, match="candidate"):
            r.flow.commit()
    with pytest.raises(ValueError, match="clock"):
        pockets.restore(inner, before, 1)
    with pytest.raises(ValueError, match="incomplete"):
        pockets.restore(inner, {}, 0)
    bad = dict(before, pocket_front_pressure=[np.nan])
    with pytest.raises(ValueError, match="vector"):
        pockets.restore(inner, bad, 0)


@pytest.mark.astra
def test_exterior_les_exchange_and_exact_resumption(tmp_path):
    pytest.importorskip("astra_les")
    cfg = dict(
        inputs(),
        kind="wing",
        steps=10,
        snapshots=10,
        checkpoint_every=5,
        ramp_steps=8,
        track_extrema=True,
        link_retry=True,
    )
    whole, start, rest = [tmp_path / x for x in ("full", "start", "rest")]
    score = execute(cfg, whole)
    execute(dict(cfg, steps=5, snapshots=5), start)
    execute(dict(cfg, snapshots=5), rest, restart=start / "restart")
    with (whole / "history.csv").open() as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert len(rows) == 10
    assert score["max_ratio"] <= 1.0
    assert score["max_joint_defect_J"] < 1e-10
    assert score["max_work_decomposition_error_J"] < 1e-17
    for name in ("front", "aft"):
        assert score["pockets"][name]["mass_defect_m3"] < 1e-20
        assert max(r[name + "_ratio"] for r in rows) <= 1.0
    with np.load(whole / "fields.npz") as data:
        external = data["force_outer"]
        assert_allclose(external[:, :, 2].sum(axis=1), [r["lift_N"] for r in rows])
        total = external.copy()
        for name in ("front", "aft"):
            assert (whole / f"pocket-{name}.vtu").is_file()
            with np.load(whole / f"pocket-{name}.npz") as pocket:
                assert_array_equal(pocket["step"], data["step"])
                total += pocket["force"]
        assert_allclose(data["force"], total, atol=1e-16)
    for name, keys in (
        ("fields", ("u", "v", "a", "force", "force_outer", "pressure")),
        ("pocket-front", ("pressure_Pa", "velocity_m_s", "potential_m2_s", "force")),
        ("pocket-aft", ("pressure_Pa", "velocity_m_s", "potential_m2_s", "force")),
    ):
        with np.load(whole / f"{name}.npz") as a, np.load(rest / f"{name}.npz") as b:
            for key in keys:
                assert_array_equal(a[key][-5:], b[key])
    from tools.pocket_study import inspect

    checked, _, _, _ = inspect(whole, cfg)
    assert checked["free_dof_residual"] < 1e-8
    assert checked["chambers"]["aft"]["max_volume_identity_error"] < 1e-10
    archive = whole / "pocket-aft.npz"
    with np.load(archive) as data:
        forged = dict(data)
    forged["pressure_Pa"][0] += 1.0
    np.savez(archive, **forged)
    with pytest.raises(ValueError, match="pressure transfer"):
        inspect(whole, cfg)
    cfg["pockets"][1]["initial_Pa"] += 1
    with pytest.raises(ValueError, match="incompatible"):
        execute(cfg, tmp_path / "wrong", restart=start / "restart")


@pytest.mark.astra
def test_physical_cut_keeps_fluid_cells_empty_and_every_interface_covered(tmp_path):
    pytest.importorskip("astra_les")
    from terra.panel_audit import audit as panels
    from terra.viewer import model, write_viewer
    from tools.evolution_audit import audit

    cfg = dict(
        inputs(), kind="wing", shape=[8, 10, 4], modes=6, steps=12, snapshots=4, ramp_steps=6
    )
    cfg["pockets"][0]["cells"] = [[1, 1, 1], [3, 4, 3]]
    cfg["pockets"][1]["cells"] = [[4, 5, 1], [6, 8, 3]]
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    design = dict(
        kind="wing-design", design=dict(volume_fraction=0.84, filter_radius_m=0.006, iterations=3)
    )
    case = dict(kind="wing-evolution", wing=cfg, design=design, cycles=2)
    out = tmp_path / "study"
    result = execute(case, out)
    full = build_wing(c)[2]
    assert result["initial_mass_kg"] == pytest.approx(full.mass)
    assert result["final_mass_kg"] < full.mass
    report, _ = audit(out)
    assert report["pocket_cells"] == 24
    assert report["initial_solid_volume_m3"] == pytest.approx(full.volumes.sum())
    assert report["initial_solid_fraction"] < 1
    assert report["volume_cap_m3"] == pytest.approx(0.84 * report["envelope_volume_m3"])
    for cut in report["cycles"]:
        assert cut["volume_m3"] <= report["volume_cap_m3"]
        retained = cut["fraction_of_initial_solid_volume"]
        assert cut["volume_fraction"] < retained < 1
        assert retained == pytest.approx(cut["volume_m3"] / full.volumes.sum())
        assert cut["mass_saving_fraction"] == pytest.approx(1 - cut["mass_kg"] / full.mass)
    void, walls = pockets.masks(c)
    for k in range(1, 3):
        root = out / f"design-{k:03d}"
        flow = out / f"flow-{k:03d}"
        summary = json.loads((root / "summary.json").read_text())
        assert summary["full_mass_kg"] == pytest.approx(full.mass)
        with np.load(root / "evolution.npz") as data:
            assert_array_equal(data["void"], void)
            assert data["protected"][walls].all()
            assert not np.any(data["density"][:, void])
        with np.load(flow / "fields.npz") as data:
            pockets.validate_cut(c, data["cell_ids"])
        assert panels(out / "flow-000", root)["positive_clearance"]
        for name in ("front", "aft"):
            with (
                np.load(out / "flow-000" / f"pocket-{name}.npz") as initial,
                np.load(flow / f"pocket-{name}.npz") as updated,
            ):
                assert_array_equal(initial["points"], updated["points"])
                assert_array_equal(initial["cells"], updated["cells"])
    series = {s["title"] for s in model(out / "flow-001")["series"]}
    assert {"front mean pressure", "aft mean pressure", "Joint energy error"} <= series
    write_viewer([out], tmp_path / "pockets.html")
    with pytest.raises(ValueError, match="overlap"):
        execute(dict(case, design=dict(design, spars=[1])), tmp_path / "intersect")
    assert not (tmp_path / "intersect" / "flow-000").exists()
    metadata = out / "flow-002" / "metadata.json"
    raw = json.loads(metadata.read_text())
    raw["structural_mass_kg"] = full.mass
    metadata.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="mass change"):
        audit(out)
