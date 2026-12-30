"""Custom solid design from nodal loads, named patches and static results."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse.csgraph import connected_components

from terra.cli import execute, read_case
from terra.materials import get_material
from terra.mesh import block
from terra.output import sha256
from terra.solid import Solid
from terra.topology import face_graph
from terra.viewer import model

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = dict(volume_fraction=0.84, filter_radius_m=0.03, iterations=3)
NPZ = dict(kind="solid-design", geometry="npz", design=OPTIONS)


def test_curved_support_keeps_hole_pads_loads_and_clamps(tmp_path):
    cfg = read_case(ROOT / "cases/custom-design.json")
    path = tmp_path / "custom.npz"
    data = runpy.run_path(str(ROOT / "tools/make_design_example.py"))["example"]()
    np.savez_compressed(path, **data)
    out = tmp_path / "custom"
    result = execute(cfg, out, source=path)
    assert result["binary_volume_fraction"] <= cfg["design"]["volume_fraction"] + 1e-10
    assert result["binary_surface"]["after"]["manifold"]
    assert result["final_compliance_J"] < result["initial_compliance_J"]
    assert result["added_m3"] > 0 and result["removed_m3"] > 0
    for key in ("full", "initial", "final", "binary"):
        each = result[f"{key}_case_compliance_J"]
        assert len(each) == 2
        assert_allclose(result[f"{key}_compliance_J"], np.mean(each))
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["input_sha256"] == sha256(path)
    assert meta["load_case_count"] == 2
    assert_allclose(meta["applied_N"], [[0, 0, -1000], [0, 150, -750]])
    assert model(out)["design"]
    loaded = data["force_N"].any(axis=(0, 2))
    reserved = (loaded | data["fixed"])[data["cells"]].any(axis=1) | data["protected"]
    with np.load(out / "evolution.npz") as all_cells, np.load(out / "binary.npz") as cut:
        assert_array_equal(all_cells["protected"], reserved)
        assert_array_equal(all_cells["density"][:, reserved], 1.0)
        assert np.isin(np.flatnonzero(reserved), cut["cell_ids"]).all()
        assert_array_equal(cut["node_ids"][cut["cells"]], data["cells"][cut["cell_ids"]])
        assert connected_components(face_graph(cut["cells"]), directed=False)[0] == 1
        rebuilt = np.zeros_like(data["force_N"])
        rebuilt[:, cut["node_ids"]] = cut["loads"]
        assert_array_equal(rebuilt, data["force_N"])
        assert_array_equal(cut["fixed"].all(axis=1), data["fixed"][cut["node_ids"]])
        # Check equilibrium for each case on the delivered, unscaled binary mesh.
        solid = Solid(cut["points"], cut["cells"], get_material("al-6061-t6"), cut["fixed"])
        for i, force in enumerate(cut["loads"]):
            u = solid.static(force)
            assert_allclose((force * u).sum(), result["binary_case_compliance_J"][i])
            balance = solid.reactions(u, force) + force
            assert_allclose(balance.sum(axis=0), 0, atol=1e-7)
            assert_allclose(np.cross(solid.points, balance).sum(axis=0), 0, atol=1e-7)
    # Replay the second operating point as in the custom design guide.
    replay = execute(
        dict(kind="solid", geometry="npz", load_case=1),
        tmp_path / "second",
        source=out / "binary.npz",
    )
    assert_allclose(2 * replay["elastic_energy_J"], result["binary_case_compliance_J"][1])


def test_patch_superposition_separate_cases_and_seed_from_changed_loads(tmp_path):
    args = dict(
        geometry=dict(type="block", size=[0.16, 0.04, 0.04], shape=[8, 2, 2]),
        material="al-6061-t6",
        supports={"x-": "xyz"},
    )
    rows = [
        dict(patch="x+", force_N=[5, 0, -8]),
        dict(patch="x+", pressure_Pa=12500, shear_Pa=[0, 500, 0]),
    ]
    reference = execute(dict(kind="solid", **args, loads=rows), tmp_path / "static")
    first = tmp_path / "first"
    cfg = dict(
        kind="solid-design",
        **args,
        design=OPTIONS,
        protect_patches=["y-"],
        load_cases=[rows, [dict(patch="x+", force_N=[0, 0, 25])]],
    )
    result = execute(cfg, first)
    assert_allclose(result["full_case_compliance_J"][0], reference["external_virtual_work_J"])
    meta = json.loads((first / "metadata.json").read_text())
    assert_allclose(meta["applied_N"], [[-15.0, 0.8, -8], [0, 0, 25]])
    i, j, _ = np.indices(args["geometry"]["shape"])
    surface = (j == 0).ravel()
    with np.load(first / "evolution.npz") as e:
        assert_array_equal(e["protected"], surface | (i == 0).ravel() | (i == 7).ravel())
        last = e["density"][-1]
    # A previous solid run writes force shaped (frames, nodes, 3).
    new = tmp_path / "new"
    result = execute(
        dict(NPZ, protected_cells=np.flatnonzero(surface).tolist()),
        new,
        source=tmp_path / "static" / "fields.npz",
        seed=first,
    )
    assert_allclose(result["full_case_compliance_J"], [reference["external_virtual_work_J"]])
    with np.load(new / "evolution.npz") as e:
        assert_array_equal(last, e["density"][0])
    assert json.loads((new / "metadata.json").read_text())["seed_sha256"] == sha256(
        first / "evolution.npz"
    )
    with pytest.raises(ValueError, match="envelope"):
        execute(
            NPZ, tmp_path / "missing-surface", source=tmp_path / "static" / "fields.npz", seed=first
        )
    simultaneous = execute(
        dict(kind="solid-design", **args, design=OPTIONS, loads=rows), tmp_path / "simultaneous"
    )
    assert_allclose(simultaneous["full_case_compliance_J"], [reference["external_virtual_work_J"]])


def test_protected_faces_and_material_axes_survive_compaction(tmp_path):
    mesh = block((0.16, 0.04, 0.04), (8, 2, 2))
    force = np.zeros_like(mesh.points)
    force[mesh.nodes("x+"), 2] = -0.2
    force[mesh.nodes("x-")[0], 0] = 1.5
    path = tmp_path / "mixed.npz"
    ids = np.where(np.arange(len(mesh.cells)) % 2, "al-6061-t6", "im7-8552")
    axes = np.repeat(np.eye(3)[None], len(ids), axis=0)
    axes[::2] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    np.savez(
        path,
        points=mesh.points,
        cells=mesh.cells,
        fixed=mesh.nodes("x-"),
        loads=force,
        protected_faces=mesh.patches["z-"][:, ::-1],
        orientations=axes,
        material_ids=ids,
    )
    out = tmp_path / "mixed"
    execute(NPZ, out, source=path)
    with np.load(out / "binary.npz") as cut:
        assert np.isin(mesh.nodes("z-"), cut["node_ids"]).all()
        assert_array_equal(cut["orientations"], axes[cut["cell_ids"]])
        assert_array_equal(cut["material_ids"], ids[cut["cell_ids"]])
        assert_array_equal(cut["loads"][0], force[cut["node_ids"]])


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"protected": np.ones(16)}, "Boolean"),
        ({"protected": np.ones(16, dtype=bool)}, "no design volume"),
        ({"force_N": [0, 0, 5]}, "nodal loads"),
        ({"loads": [0, 0, 5]}, "exactly one"),
        ({"force_N": np.zeros((54, 3))}, "free degree"),
        ({"protected_faces": [[6, 7, 9, 10]]}, "exterior"),
    ],
)
def test_reject_bad_source(tmp_path, bad, message):
    mesh = block((0.16, 0.04, 0.02), (8, 2, 1))
    force = np.zeros_like(mesh.points)
    force[mesh.nodes("x+"), 2] = -1
    data = dict(points=mesh.points, cells=mesh.cells, fixed=mesh.nodes("x-"), force_N=force)
    path = tmp_path / "mesh.npz"
    np.savez(path, **dict(data, **bad))
    with pytest.raises(ValueError, match=message):
        execute(dict(NPZ, material="al-6061-t6"), tmp_path / "rejected", source=path)


def test_reject_nonconnected_or_overconstrained_envelope(tmp_path):
    with pytest.raises(ValueError, match="source"):
        execute(NPZ, tmp_path / "without")
    mesh = block((0.16, 0.04, 0.02), (8, 2, 1))
    force = np.zeros_like(mesh.points)
    force[mesh.nodes("x+"), 2] = -1
    path = tmp_path / "one.npz"
    np.savez(path, points=mesh.points, cells=mesh.cells, fixed=mesh.nodes("x-"), force_N=force)
    cfg = dict(NPZ, material="al-6061-t6")
    with pytest.raises(ValueError, match="zero-based"):
        execute(dict(cfg, protected_cells=[16]), tmp_path / "bounds", source=path)
    with pytest.raises(ValueError, match="no design volume"):
        execute(
            dict(cfg, design=dict(OPTIONS, volume_fraction=0.2)), tmp_path / "budget", source=path
        )
    # Remove one full slice of cells. Interface points still belong to one
    # adjacent slice, so the mesh stays compact but becomes disconnected.
    divided = tmp_path / "two.npz"
    np.savez(
        divided,
        points=mesh.points,
        cells=np.delete(mesh.cells, [6, 7], axis=0),
        fixed=mesh.nodes("x-"),
        force_N=force,
    )
    with pytest.raises(ValueError, match="face-connected"):
        execute(cfg, tmp_path / "split", source=divided)
