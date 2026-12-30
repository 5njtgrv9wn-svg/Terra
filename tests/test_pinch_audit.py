"""Static and modal checks of zero-section contact sensitivity."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.harmonic_design import tip_measurement
from terra.layup import clamped_wing, material_summary
from terra.materials import get_material
from terra.mesh import block, compact_mesh, skin
from terra.output import save_json
from terra.solid import Solid
from terra.solid_archive import material_arrays
from terra.wing import WingCase
from tools.pinch_audit import _edges, _release, audit, compare, separate


def specimen(bottom=False):
    # Two diagonally adjacent vertical legs. A solid slab at the top
    # connects the legs, so a global face test is insufficient.
    m = block((0.02, 0.02, 0.03), (2, 2, 3))
    i, j, k = np.indices(m.shape)
    cells = np.flatnonzero((i == j) | (k == 2) | ((k == 0) & bottom))
    nodes = np.unique(m.cells[cells])
    x = m.points[nodes]
    solid = Solid(
        x, np.searchsorted(nodes, m.cells[cells]), get_material("al-6061-t6"), x[:, 2] >= 0.02
    )
    return m, solid, nodes, cells


def test_slotted_post_changes_shear_and_transmission(tmp_path):
    mesh, model, nodes, cells = specimen()
    released = _release(model)
    assert len(_edges(model.cells)) == 2
    assert len(_edges(released.solid.cells)) == 0
    assert len(released.pairs) == 2
    assert np.array_equal(np.sort(nodes[released.original[len(nodes) :]]), mesh.indices[1, 1, :2])
    force = np.zeros_like(model.points)
    force[np.searchsorted(nodes, mesh.indices[0, 0, 0]), 2] = -100.0
    v = released.solid.static(released.extend(force))
    # The second leg is independently clamped and unloaded after release.
    probe = np.searchsorted(nodes, mesh.indices[2, 2, 0])
    np.testing.assert_array_equal(v[probe], 0.0)
    assert np.linalg.norm(model.static(force)[probe]) > 1.0e-10
    for name, payload in (
        ("case", dict(kind="solid-design")),
        ("status", dict(status="complete")),
        ("metadata", dict(material=material_summary(model))),
        ("summary", dict(binary_compliance_J=np.sum(force * model.static(force)))),
    ):
        save_json(tmp_path / (name + ".json"), payload)
    np.savez(tmp_path / "evolution.npz", points=mesh.points, cells=mesh.cells)
    np.savez(
        tmp_path / "binary.npz",
        points=model.points,
        cells=model.cells,
        node_ids=nodes,
        cell_ids=cells,
        fixed=model.fixed,
        loads=force[None],
        **material_arrays(model),
    )
    result = audit(tmp_path)
    assert result["tied"]["mean_compliance_J"] < result["released"]["mean_compliance_J"]
    assert result["transmission"]["peak_branch_N"] > 1
    assert result["transmission"]["max_relative_motion_m"] > 0
    assert result["transmission"]["max_join_residual_N"] < 1.0e-8
    with pytest.raises(ValueError, match="load or a probe"):
        released.extend(np.ones_like(force))
    mask = model.fixed.copy()
    mask[released.pairs[0, 0], 0] = True
    other = Solid(model.points, model.cells, model.materials, mask)
    with pytest.raises(ValueError, match="support side"):
        _release(other)


def test_only_corner_needs_split_even_with_regular_edges():
    # Remove six of eight cells incident to an interior vertex of a larger
    # body. Its two remaining cells share only the central corner.
    m = block((1, 1, 1), (4, 4, 4))
    i, j, k = np.indices(m.shape)
    inner = np.isin(i, [1, 2]) & np.isin(j, [1, 2]) & np.isin(k, [1, 2])
    cells = m.cells[(~inner | ((i == j) & (j == k))).ravel()]
    cc, ids, pairs = separate(cells, len(m.points))
    assert len(_edges(cells)) == 0
    assert len(pairs) == 1
    assert ids[-1] == m.indices[2, 2, 2]
    np.testing.assert_array_equal(ids[cc], cells)


def test_short_edge_can_be_nonmanifold_despite_single_nodal_fans():
    # Both endpoints still have ordinary face paths through the end caps.
    # There is no independent Q1 displacement DOF inside the contact edge.
    _, solid, _, _ = specimen(bottom=True)
    release = _release(solid)
    assert len(_edges(solid.cells)) == len(_edges(release.solid.cells)) == 1
    assert len(release.pairs) == 0


def test_two_designs_and_a_common_harmonic_load(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "cases/wing-sharp.json").read_text())
    cfg["shape"] = [6, 8, 4]
    wing = tmp_path / "wing"
    wing.mkdir()
    save_json(wing / "case.json", cfg)
    cfg.pop("kind")
    case = WingCase(**cfg)
    mesh = case.structural_geometry
    ids = np.arange(len(mesh.points))
    step = np.linspace(1, case.steps, 81, dtype=int)
    amplitude = np.sin(2 * np.pi * case.gust_frequency_Hz * case.dt * step)
    force = 1.0e-4 * amplitude[:, None, None] * tip_measurement(case, mesh)
    np.savez(
        wing / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        node_ids=ids,
        step=step,
        force=force,
    )
    save_json(wing / "status.json", dict(status="complete", samples=case.steps))
    save_json(wing / "metadata.json", dict(rayleigh_s=1.0e-4))
    for name in ("seed", "cut"):
        path = tmp_path / name
        path.mkdir()
        mask = skin(mesh.shape).reshape(mesh.shape)
        mask[2, 2, :] = True
        if name == "seed":
            mask[3, 3, :] = True
        cell_ids = np.flatnonzero(mask)
        nodes = np.unique(mesh.cells[cell_ids])
        compact = compact_mesh(mesh, nodes, cell_ids)
        solid = clamped_wing(case, compact)
        save_json(path / "case.json", dict(kind="wing-design"))
        save_json(path / "status.json", dict(status="complete"))
        save_json(path / "metadata.json", dict(case=cfg, material=material_summary(solid)))
        np.savez(path / "evolution.npz", points=mesh.points, cells=mesh.cells)
        np.savez(
            path / "binary.npz",
            points=solid.points,
            cells=solid.cells,
            node_ids=nodes,
            cell_ids=cell_ids,
            fixed=solid.fixed,
            **material_arrays(solid),
        )
    report = compare(wing, tmp_path / "seed", tmp_path / "cut")
    assert report["fit"]["source"] == "saved fields"
    assert report["seed"]["transmission"]["peak_branch_N"] > 0
    assert report["cut"]["transmission"] is None
    assert report["cut"]["released"]["harmonic"]["tip_m"] == pytest.approx(
        report["cut"]["tied"]["harmonic"]["tip_m"]
    )


def test_archived_contact_effects():
    study = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/studies/pinch.json").read_text()
    )
    bracket, growth, pockets = study["designs"]
    common = study["comparison"]
    seed, cut = common["seed"], common["cut"]
    for d, edges, copies in zip(
        [bracket, growth, pockets, seed, cut], [4, 16, 4, 4, 10], [2, 12, 3, 2, 7]
    ):
        assert len(d["nonmanifold_edge_node_ids"]) == edges
        assert len(d["duplicated_node_ids"]) == copies
        assert d["remaining_nonmanifold_edges"] == 0
        a, b = d["tied"], d["released"]
        for item in [a, b]:
            assert len(item["compliance_J"]) == d["load_cases"] == len(item["peak_by_case_Pa"])
            assert item["peak_Pa"] == max(item["peak_by_case_Pa"])
            assert item["peak_by_case_Pa"][item["stress_case"]] == item["peak_Pa"]
            assert item["mean_compliance_J"] == pytest.approx(np.mean(item["compliance_J"]))
            assert item["max_relative_residual"] < 1.0e-6
            assert item["max_relative_modal_residual"] < 1.0e-5
            assert item["max_displacement_m"] >= item["displacement_at_max_compliance_m"]
        assert np.all(
            np.array(a["compliance_J"]) <= np.array(b["compliance_J"]) * 1.000001 + 1.0e-17
        )
        assert np.all(np.array(a["frequency_Hz"]) * 1.000001 >= b["frequency_Hz"])
        assert d["transmission"]["peak_branch_N"] > 0
        assert d["transmission"]["max_join_residual_N"] < 1.0e-9
    assert bracket["tied"]["compliance_case"] != bracket["tied"]["displacement_case"]
    assert bracket["transmission"]["peak_branch_N"] == pytest.approx(103.962, rel=1.0e-5)
    assert len(common["steps"]) == seed["load_cases"] == cut["load_cases"] == 81
    assert common["harmonic_frequency_Hz"] == 37.5
    for model in ("tied", "released"):
        assert common["steps"][seed[model]["stress_case"]] == 700
        assert common["steps"][cut[model]["stress_case"]] == 700
        assert 1 - cut[model]["peak_Pa"] / seed[model]["peak_Pa"] == pytest.approx(
            0.8437, abs=0.0001
        )
        assert cut[model]["harmonic"]["tip_m"] > seed[model]["harmonic"]["tip_m"]
