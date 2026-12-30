"""Check actual restoration, independent static replay and load-path attribution."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra.cli import execute, main
from terra.loads import load_path
from terra.output import Run
from terra.topology import face_graph
from tools.restoration import AREA, CASE, E, H, support, verify


def test_analytic_cycle_and_physical_cut_restoration(tmp_path):
    root = tmp_path / "cycle"
    a, b, c = verify(root)
    assert [s["regrown_cells"] for s in (a, b, c)] == [0, 6, 6]
    swapped = b["binary_change_from_seed"]
    reset = c["binary_change_from_seed"]
    assert_array_equal(swapped["added_cell_ids"], reset["removed_cell_ids"])
    assert_array_equal(swapped["removed_cell_ids"], reset["added_cell_ids"])
    assert_allclose([swapped["added_m3"], swapped["removed_m3"]], 3 * H**3)
    folder = root / "design-2"
    out = root / "loads.json"
    assert main(["loads", str(folder), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    peak = report["highest_stress"]
    assert report["load_cases_zero_based"] == [0, 1]
    assert peak["stress_peak_case_zero_based"] == 0 and b["max_compliance_case"] == 1
    assert peak["material"] == "axial-check"
    assert peak["center_m"][1] == pytest.approx(4.5 * H)
    assert report["mean_elastic_J"] == pytest.approx(np.mean(b["reference_case_compliance_J"]) / 2)
    # Ten identical cells in each loaded arm, and zero in the plate and idle arm.
    # The switched arm carries 120² + 95² and the centre carries 100².
    share = (120**2 + 95**2) / (120**2 + 95**2 + 100**2)
    assert_allclose(report["volume_for_half_energy"], (0.5 / share) * 10 / 37)
    assert_allclose(report["volume_for_90pct_energy"], (1 + (0.9 - share) / (1 - share)) * 10 / 37)
    for option in (dict(first_step=1), dict(modes=True)):
        with pytest.raises(ValueError, match="independent"):
            load_path(folder, **option)
    # Independently integrate the oriented OBJ boundary through triangles.
    lines = (folder / "binary.obj").read_text().splitlines()
    xyz = np.array([row.split()[1:] for row in lines if row.startswith("v ")], float)
    faces = np.array([row.split()[1:] for row in lines if row.startswith("f ")], int) - 1
    with np.load(folder / "binary.npz") as cut:
        assert_array_equal(xyz, cut["points"])
    triangles = faces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    signed_volume = np.linalg.det(xyz[triangles]).sum() / 6
    assert_allclose(signed_volume, 37 * H**3)


def test_replay_custom_cut_and_keep_original_ids_and_reserved_unloaded_cells(tmp_path):
    data, _ = support(0)
    src, folder = tmp_path / "mesh.npz", tmp_path / "design"
    np.savez(src, **data, enhanced=False)
    result = execute(CASE, folder, source=src)
    archive = folder / "binary.npz"
    static = dict(kind="solid", geometry="npz")
    for k, case in enumerate((None, True, 1.0, -1, 2)):
        with pytest.raises(ValueError, match="load_case"):
            execute(dict(static, load_case=case), tmp_path / f"bad-{k}", source=archive)
    replay = tmp_path / "replay"
    solved = execute(dict(static, load_case=0), replay, source=archive)
    assert_allclose(solved["external_virtual_work_J"], result["binary_case_compliance_J"][0])
    assert_allclose(solved["max_displacement_m"], 120 * 5 * H / (E * AREA))
    assert_allclose(solved["reaction_N"], [-120, 0, 0], atol=1e-10)
    hit = load_path(replay)["highest_stress"]
    with np.load(archive) as cut, np.load(replay / "fields.npz") as f:
        assert hit["original_cell"] == cut["cell_ids"][hit["cell"]]
        assert bool(cut["protected"][hit["cell"]]) == hit["protected"]
        assert len(cut["cell_ids"]) == 37 and cut["protected"].sum() == 22
        assert not f["enhanced"] and not cut["enhanced"]
        assert_array_equal(f["force"][0], cut["loads"][0])
        assert_allclose(f["energy_density"][0], cut["energy_density_by_case"][0], atol=1e-20)
        for key in ("custom_materials_json", "protected", "fixed", "cell_ids", "node_ids"):
            assert_array_equal(f[key], cut[key])
    cfg = dict(kind="solid-design", geometry="npz", design=dict(CASE["design"], volume_fraction=1))
    sub = tmp_path / "again"
    execute(cfg, sub, source=replay / "fields.npz")
    with np.load(archive) as cut, np.load(sub / "evolution.npz") as nxt:
        assert_array_equal(cut["protected"], nxt["protected"])


def test_legacy_design_load_report_resolves_all_cases_from_metadata(tmp_path):
    data, _ = support(0)
    src, folder = tmp_path / "mesh.npz", tmp_path / "design"
    np.savez(src, **data)
    execute(CASE, folder, source=src)
    current = load_path(folder)
    archive = folder / "binary.npz"
    with np.load(archive) as cut:
        old = {k: cut[k] for k in ("points", "cells", "fixed", "cell_ids", "loads", "material_ids")}
    np.savez(archive, **old)
    legacy = load_path(folder)
    assert_allclose(legacy["case_elastic_J"], current["case_elastic_J"])
    assert legacy["highest_stress"]["stress_peak_case_zero_based"] == 0


def test_finite_custom_solid_replays_compatible_reference_tangent(tmp_path):
    data, _ = support(0)
    src, folder = tmp_path / "mesh.npz", tmp_path / "finite"
    np.savez(src, **data)
    execute(
        dict(
            kind="solid", geometry="npz", load_case=1, material=CASE["material"], formulation="stvk"
        ),
        folder,
        source=src,
    )
    with np.load(folder / "fields.npz") as fields:
        assert not fields["enhanced"]
        assert_array_equal(fields["force"][0], data["force_N"][1])
    result = execute(
        dict(kind="solid", geometry="npz"), tmp_path / "linear", source=folder / "fields.npz"
    )
    assert_allclose(result["external_virtual_work_J"], (95**2 + 100**2) * 5 * H / (E * AREA))


def test_hydrofoil_report_uses_saved_material_and_uneven_frame_spacing(tmp_path):
    data, _ = support(0)
    n = len(data["cells"])
    folder = tmp_path / "hydrofoil"
    with Run(folder, dict(kind="hydrofoil")) as run:
        run.metadata["material"] = dict(id="hydrofoil-law")
        np.savez(
            folder / "fields.npz",
            points=data["points"],
            cells=data["cells"],
            volume=np.full(n, H**3),
            step=[1, 2, 5],
            energy_density=np.outer([3.0, 1.0, 2.0], np.ones(n)),
            peak_von_mises=np.outer([2.0, 3.0, 1.0], np.ones(n)),
        )
    report = load_path(folder)
    assert report["highest_stress"]["material"] == "hydrofoil-law"
    assert report["highest_stress"]["stress_peak_step"] == 2
    assert_allclose(report["mean_elastic_J"], (2 + 3 * 1.5) / 4 * n * H**3)


def test_overlapping_hexes_do_not_provide_a_shared_face_path():
    # Both bricks use the same lower face, with distinct upper nodes.
    cells = np.array([np.arange(8), [0, 1, 2, 3, 8, 9, 10, 11]])
    with pytest.raises(ValueError, match="winding"):
        face_graph(cells)


def test_archive_rejects_ambiguous_material_law_and_nonreal_inputs(tmp_path):
    data, _ = support(0)
    law = CASE["material"]
    data.update(
        material_ids=np.full(len(data["cells"]), law["id"]), custom_materials_json=json.dumps([law])
    )
    cfg = dict(kind="solid", geometry="npz", load_case=0)
    src = tmp_path / "ambiguous.npz"
    for k, (change, message) in enumerate(
        [
            (dict(custom_materials_json=json.dumps([law, law])), "repeated custom"),
            (dict(points=data["points"].astype(complex)), "real numbers"),
            (dict(enhanced="false"), "Boolean"),
            (dict(cell_ids=np.zeros(len(data["cells"]), dtype=int)), "unique"),
        ]
    ):
        np.savez(src, **dict(data, **change))
        with pytest.raises(ValueError, match=message):
            execute(cfg, tmp_path / str(k), source=src)
