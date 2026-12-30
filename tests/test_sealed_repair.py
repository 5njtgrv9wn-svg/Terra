"""Two-chamber regression with a localized startup load missed by all ordinary frames."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra import enclosed, pockets, viewer
from terra.cavity import _boundary
from terra.envelope import CellEnvelope
from terra.harmonic_design import tip_measurement
from terra.layup import clamped_wing
from terra.mesh import compact_mesh, skin
from terra.output import save_json, sha256
from terra.panel_audit import _unit_load
from terra.profile import sharp_skin
from terra.sealed_repair import (
    Controls,
    _aft,
    _fore,
    _history,
    compare,
    motion,
    pressure_box,
    run_search,
)
from terra.solid_archive import material_arrays
from terra.wing import WingCase, build_wing
from terra.wing_clearance import WingClearance, retained
from terra.wing_cut import validate_topology
from tools.sealed_repair import main


def specimen(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / "cases/wing-enclosed-impulse.json").read_text())
    cfg.update(shape=[6, 8, 4], steps=10, ramp_steps=5, snapshots=5)
    for p, x in zip(cfg["pockets"], (1, 4)):
        p["cells"] = [[x, 3, 1], [x + 1, 4, 3]]
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    full = c.structural_geometry
    void, wall = pockets.masks(c)
    protected = skin(full.shape) | wall
    active = protected.reshape(full.shape).copy()
    active[2, 1] = True
    active = active.ravel()
    baseline, seed, source = [tmp_path / name for name in ("baseline", "seed", "source")]
    for path in (baseline, seed, source):
        path.mkdir()
    loads = np.zeros((c.steps, *full.points.shape))
    loads += 1e-4 * tip_measurement(c, full)
    normal = np.array([np.sin(np.deg2rad(c.alpha_deg)), 0, np.cos(np.deg2rad(c.alpha_deg))])
    lo, hi = full.indices[2, 6, [0, -1]]
    loads[1, lo] += 0.04 * normal
    loads[1, hi] -= 0.04 * normal
    for folder, mk in [(baseline, ~void), (source, active)]:
        ids = np.flatnonzero(mk)
        mesh = compact_mesh(full, np.unique(full.cells[ids]), ids)
        solid = clamped_wing(c, mesh)
        f = loads[:, mesh.node_ids]
        step = np.linspace(1, c.steps, c.snapshots, dtype=int)
        snap = step - 1
        outer = f.copy()
        for p in c.pockets:
            box = np.arange(len(full.cells)).reshape(c.shape)[p.box()].ravel()
            faces = np.searchsorted(mesh.node_ids, _boundary(full.cells[box])[:, [0, 3, 2, 1]])
            wall_surface = enclosed.skin(mesh.points, faces)
            wet = wall_surface.ids
            chamber = np.zeros_like(f)
            chamber[:, wet[0], 0] = 1e-7
            f += chamber
            np.savez(
                folder / f"pocket-{p.name}.npz",
                step=step,
                force=chamber[snap],
                wall_triangles=wet[wall_surface.triangles],
            )
        u = np.stack([solid.static(load) for load in f])
        e = CellEnvelope(solid, ids)
        for k in range(c.steps):
            e.observe(k + 1, u[k], f[k])
        report = e.write(folder)
        save_json(folder / "case.json", cfg)
        save_json(folder / "status.json", dict(status="complete", samples=c.steps))
        save_json(folder / "summary.json", dict(envelope=report))
        fields = [solid.fields(x) for x in u[snap]]
        common = dict(
            node_ids=mesh.node_ids, cell_ids=mesh.cell_ids, points=mesh.points, cells=mesh.cells
        )
        np.savez(
            folder / "fields.npz",
            **common,
            step=step,
            u=u[snap],
            force=f[snap],
            force_outer=outer[snap],
            volume=solid.volumes,
            faces=sharp_skin(mesh, c).faces,
            material_ids=np.repeat(c.material, len(ids)),
            peak_von_mises=np.stack([s.peak_von_mises for s in fields]),
            energy_density=np.stack([s.energy_density for s in fields]),
        )
    save_json(
        seed / "case.json",
        dict(
            kind="wing-design",
            first_step=6,
            design=dict(volume_fraction=0.95, filter_radius_m=0.006, iterations=1),
        ),
    )
    save_json(seed / "status.json", dict(status="complete"))
    np.savez(
        seed / "binary.npz",
        **common,
        fixed=solid.fixed,
        protected=protected[ids],
        **material_arrays(solid),
    )
    np.savez(
        seed / "evolution.npz",
        cells=full.cells,
        points=full.points,
        protected=protected,
        void=void,
        density=active[None].astype(float),
    )
    save_json(seed / "metadata.json", dict(load_sha256=sha256(baseline / "fields.npz")))
    save_json(source / "metadata.json", dict(design_sha256=sha256(seed / "binary.npz")))
    return c, baseline, seed, source


def test_real_cut_regrowth_peak_and_replay(tmp_path):
    c, baseline, seed, source = specimen(tmp_path)
    out = tmp_path / "repair"
    main(
        [
            "search",
            str(baseline),
            str(seed),
            str(source),
            "--out",
            str(out),
            "--pressure-pa",
            "1",
            "--max-increase",
            "0.2",
        ]
    )
    report = json.loads((out / "summary.json").read_text())["study"]
    old = build_wing(c, seed)[0]
    new, _, solid = build_wing(c, out)
    assert (
        set(report["change"]["removed_cell_ids"])
        == set(old.cell_ids) - set(new.cell_ids)
        == {69, 70}
    )
    assert (
        set(report["change"]["added_cell_ids"]) == set(new.cell_ids) - set(old.cell_ids) == {85, 86}
    )
    assert report["final_mass_kg"] <= report["initial_mass_kg"] * (1 + 1e-12)
    for hist in report["histories"]:
        assert hist["source"]["critical"]["stress_step"] == 2
        assert (
            hist["seed"]["saved_peak_Pa"]
            < hist["cut"]["peak_stress_Pa"]
            < hist["seed"]["peak_stress_Pa"]
        )
    assert len(viewer.model(out)["loadLabels"]) == c.snapshots + 1
    with np.load(out / "binary.npz") as data:
        # Independent sparse equilibrium at the critical, otherwise missing step.
        with np.load(source / "envelope.npz") as e:
            f = np.zeros_like(c.structural_geometry.points)
            f[old.node_ids] = e["critical_force"]
        np.testing.assert_array_equal(data["loads"][1], f[new.node_ids])
        u = solid.static(f[new.node_ids])
        np.testing.assert_allclose(data["displacement"], u, atol=1e-13, rtol=1e-8)
    result = motion(source, seed, out)
    check = result["motion"]
    coarse, fine = check["cut"]["transient"]
    assert fine["peak_tip_m"] == pytest.approx(coarse["peak_tip_m"], rel=0.01)
    assert fine["max_energy_error_over_absolute_work"] < 1e-9
    # Synthetic archived displacements are instantaneous statics. Loads
    # interpolated from snapshots never see the step-2 pulse.
    assert check["seed"]["transient"][-1]["relative_tip_error_at_saved_times"] > 0.99
    path = tmp_path / "motion.json"
    save_json(path, result)
    bundle = compare(source, seed, [(out, path)])
    assert bundle["pressure_sweep"]["posts"]["filled_walls"]["corners"] == 8
    result["cut_binary_sha256"] = "other"
    save_json(path, result)
    with pytest.raises(ValueError, match="mismatched"):
        compare(source, seed, [(out, path)])


def test_bad_links_or_inconsistent_chamber_fail_closed(tmp_path):
    c, baseline, seed, source = specimen(tmp_path)
    save_json(source / "metadata.json", dict(design_sha256="bad"))
    with pytest.raises(ValueError, match="chain"):
        run_search(baseline, seed, source, tmp_path / "repair")
    path = source / "pocket-aft.npz"
    with np.load(path) as data:
        state = dict(data)
    state["force"] *= 2
    np.savez(path, **state)
    with pytest.raises(ValueError, match="reconstruct"):
        _history(source, c, c.structural_geometry)
    state["wall_triangles"][:] = state["wall_triangles"][:, ::-1]
    np.savez(path, **state)
    with pytest.raises(ValueError, match="chamber"):
        _history(source, c, c.structural_geometry)


def test_reject_false_extremum_and_infeasible_exchange(tmp_path):
    c, baseline, seed, source = specimen(tmp_path)
    with pytest.raises(ValueError, match="no improved"):
        run_search(baseline, seed, source, tmp_path / "bad", Controls(min_gap=1))
    assert not (tmp_path / "bad/binary.npz").exists()
    with pytest.raises(ValueError, match="layer templates"):
        run_search(baseline, seed, source, tmp_path / "wrong-template", layers=6)
    with np.load(source / "envelope.npz") as data:
        state = dict(data)
    state["critical_u"] *= 2
    state["critical_u_elastic"] *= 2
    np.savez(source / "envelope.npz", **state)
    with pytest.raises(ValueError, match="envelope checksum"):
        _history(source, c, c.structural_geometry)
    # Model a writer that faithfully checksums an inconsistent displacement.
    # The independent mechanical check must catch this even with a valid digest.
    report_path = source / "summary.json"
    report = json.loads(report_path.read_text())
    report["envelope"]["archive_sha256"] = sha256(source / "envelope.npz")
    save_json(report_path, report)
    with pytest.raises(ValueError, match="critical stress"):
        _history(source, c, c.structural_geometry)


@pytest.mark.parametrize(
    "opts",
    [
        dict(pressure_Pa=0),
        dict(span_radius=-1),
        dict(max_increase=np.nan),
        dict(min_gap=True),
        dict(finalists=0),
    ],
)
def test_invalid_search_controls(opts):
    with pytest.raises(ValueError):
        Controls(**opts)


def test_pressure_corner_response_matches_independent_static_solve(tmp_path):
    c, _, seed, _ = specimen(tmp_path)
    pressure = 75.0
    info = pressure_box(c, seed, pressure)
    mesh, surface, solid = build_wing(c, seed)
    guard = WingClearance(mesh, surface)
    full = c.structural_geometry
    patches = [surface.ids[surface.triangles]]
    for p in c.pockets:
        box = np.arange(len(full.cells)).reshape(c.shape)[p.box()].ravel()
        faces = np.searchsorted(mesh.node_ids, _boundary(full.cells[box]))
        patches.append(faces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3))

    def direct(signs):
        force = np.zeros_like(solid.points)
        for i, (sign, tri) in enumerate(zip(signs, patches)):
            a, b, d = solid.points[tri].transpose(1, 0, 2)
            share = (-1 if i == 0 else 1) * pressure * sign * np.cross(b - a, d - a) / 6
            for ids in tri.T:
                np.add.at(force, ids, share)
        return solid.static(force)

    box = info["filled_walls"]
    assert solid.fields(direct(box["peak_signs"])).peak_von_mises.max() == pytest.approx(
        box["peak_Pa"], rel=1e-7
    )
    assert guard(direct(box["gap_signs"])) == pytest.approx(box["gap"], abs=1e-9)
    expanded = info["including_dry_voids"]
    assert expanded["corners"] > box["corners"]
    assert expanded["peak_Pa"] >= box["peak_Pa"]
    assert expanded["gap"] <= box["gap"]


def test_irregular_acoustic_pressure_uses_wet_faces_not_whole_box():
    cfg = json.loads((Path(__file__).parents[1] / "cases/wing-enclosed-impulse.json").read_text())
    cfg.pop("kind")
    shape = (6, 8, 4)
    selected = np.ravel_multi_index([[2, 2, 3], [3, 4, 3], [1, 1, 1]], shape)
    cfg.update(
        shape=list(shape),
        pockets=[
            dict(
                name="air",
                cells=[[2, 3, 1], [4, 5, 2]],
                cell_ids=selected.tolist(),
                rho_kg_m3=1.2,
                sound_m_s=343,
                initial_Pa=50.0,
            )
        ],
    )
    c = WingCase(**cfg)
    report = pressure_box(c, None, 50.0)
    mesh, surface, solid = build_wing(c)
    (region,) = pockets.regions(c, mesh)
    assert len(region.flow.cells) == 3
    assert not report["dry_void_sizes"].size
    box = report["filled_walls"]
    assert box["corners"] == 4
    a, b = box["peak_signs"]
    load = a * 50.0 * _unit_load(surface) + b * region.surface.distribute(region.flow.forces())
    exact = solid.fields(solid.static(load)).peak_von_mises.max()
    assert box["peak_Pa"] == pytest.approx(exact, rel=1e-7)


@pytest.mark.parametrize("count", [6, 7])
def test_example_layer_neighborhood_reconstructs_archived_integral_cut(count):
    root = Path(__file__).parents[1]
    cfg = json.loads((root / "cases/wing-enclosed-impulse.json").read_text())
    cfg.pop("kind")
    c = WingCase(**cfg)
    full = c.structural_geometry
    void, walls = pockets.masks(c)
    fixed = (retained(full.shape, [5, 8, 10]) | walls).reshape(full.shape)
    seed = fixed.copy()
    seed[1:5, 1] = seed[6, 1] = seed[2, 12] = True
    seed[1, 12, 4] = True
    report = json.loads((root / "docs/studies/sealed-repair.json").read_text())["layer_options"][
        str(count)
    ]
    final = seed.copy()
    final.ravel()[report["change"]["removed_cell_ids"]] = False
    final.ravel()[report["change"]["added_cell_ids"]] = True
    assert final[fixed].all() and not final.ravel()[void].any()
    assert final.sum() == 933
    validate_topology(full.cells[final.ravel()])
    forwards = [x for x in _fore(seed, fixed, count) if np.array_equal(x[:9], final[:9])]
    assert len(forwards) == 1
    assert any(np.array_equal(x, final) for x in _aft(forwards[0], 10))
    solid = clamped_wing(c, full)
    assert solid.volumes @ final.ravel() < solid.volumes @ seed.ravel()
    assert solid.volumes @ final.ravel() / solid.volumes.sum() == pytest.approx(
        report["volume_fraction"], rel=1e-12
    )
    seed[7, 14, 2] = True
    with pytest.raises(ValueError, match="original three-spar"):
        list(_fore(seed, fixed, count))
