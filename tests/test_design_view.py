"""Physical design history, archived field attribution and fluid profile display."""

import base64
import json
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra.cli import execute
from terra.mesh import wing
from terra.output import save_json, sha256
from terra.profile import ProfileSkin, wall_archive
from terra.span import SectionTransfer
from terra.viewer import _link_designs, _wall_sections, model, write_viewer
from tools.restoration import verify


def _decode(a):
    raw = zlib.decompress(base64.b64decode(a["z"]))
    return np.frombuffer(raw, dtype="<" + a["type"] + "4").reshape(a["shape"])


def _payload(dest, *paths):
    write_viewer(paths, dest)
    raw = dest.read_text().split('id="data">')[1].split("</script>")[0]
    return json.loads(raw)["models"]


def test_design_changes_by_original_id_and_all_case_extrema(tmp_path):
    root = tmp_path / "arms"
    stages = verify(root)
    models = _payload(tmp_path / "all.html", root)
    assert len(models) == 3 and "priorIDs" not in models[0]
    one, two, three = models
    assert one["nextCase"] == 1 and three["previousCase"] == 1
    assert two["previousCase"] == 0 and two["nextCase"] == 2
    for i in (1, 2):
        before, after = models[i - 1 : i + 1]
        prior, current = map(_decode, (after["priorIDs"], after["binaryIDs"]))
        assert_array_equal(prior, _decode(before["binaryIDs"]))
        change = stages[i]["binary_change_from_seed"]
        assert_array_equal(np.setdiff1d(current, prior), change["added_cell_ids"])
        assert_array_equal(np.setdiff1d(prior, current), change["removed_cell_ids"])
        restored = change["added_cell_ids"]
        by_role = {v.get("role"): v for v in after["fields"]}
        assert not after["recoveredFields"]
        assert all(by_role[k]["shared"] for k in ("stress", "density", "energy"))
        assert_allclose(by_role["stress"]["bounds"], [600000, 600000])
        assert all(
            after["priorMaterials"][str(k)] == "axial-check" for k in change["removed_cell_ids"]
        )
        assert_array_equal(_decode(after["peakCase"])[restored], 0)
        assert_allclose(_decode(by_role["stress"]["values"])[restored], 600000)
        each = _decode(by_role["energy"]["cases"])
        assert_allclose(2 * each.sum(axis=1), stages[i]["reference_case_compliance_J"], rtol=3e-7)
        assert_allclose(_decode(by_role["energy"]["values"]), each.mean(axis=0), rtol=2e-7)
        assert np.all(_decode(after["previousEnergy"])[change["removed_cell_ids"]] > 0)
        assert after["cutMaterials"] == ["axial-check"] * 37
    # Static reanalysis uses compact indices. A picked cell still names its original ID.
    replay = tmp_path / "replay"
    execute(
        dict(kind="solid", geometry="npz", load_case=1),
        replay,
        source=root / "design-2" / "binary.npz",
    )
    assert_array_equal(_decode(model(replay)["originalCells"]), _decode(two["binaryIDs"]))


def test_legacy_fields_and_missing_seed_are_distinct(tmp_path):
    root = tmp_path / "arms"
    verify(root)
    p, q = root / "design-1", root / "design-2"
    # A single new design can report changes without bundling the prior result.
    current = model(q)
    assert "priorIDs" in current and "previousEnergy" not in current
    summary = json.loads((q / "summary.json").read_text())
    summary.pop("binary_change_from_seed")
    save_json(q / "summary.json", summary)
    with np.load(q / "binary.npz") as z:
        legacy = {k: z[k] for k in z if not k.endswith("_by_case")}
    np.savez(q / "binary.npz", **legacy)
    old = model(q)
    assert old["recoveredFields"] and "priorIDs" not in old
    assert_array_equal(_decode(old["peakCase"]), _decode(current["peakCase"]))
    # Reversed input order is harmless. A similar mesh with a different digest is not a seed.
    reverse = _payload(tmp_path / "reverse.html", q, p)
    assert reverse[0]["previousCase"] == 1
    meta = json.loads((q / "metadata.json").read_text())
    meta["seed_sha256"] = "0" * 64
    save_json(q / "metadata.json", meta)
    unrelated = _payload(tmp_path / "other.html", p, q)
    assert "previousCase" not in unrelated[1] and "priorIDs" not in unrelated[1]
    legacy.pop("loads")
    np.savez(q / "binary.npz", **legacy)
    saved_only = model(q)
    assert "loadLabels" not in saved_only and "peakCase" not in saved_only
    assert [f["label"] for f in saved_only["fields"] if f.get("values")] == [
        "Material fraction",
        "Saved von Mises stress",
    ]


def test_reject_false_correspondence_and_match_cut_trajectory(tmp_path):
    root = tmp_path / "arms"
    verify(root)
    p = root / "design-2"
    item = model(p)
    q = tmp_path / "dynamic"
    q.mkdir()
    save_json(q / "metadata.json", dict(design_sha256=sha256(p / "binary.npz")))
    with np.load(p / "binary.npz") as z:
        cut = dict(z)
    np.savez(q / "fields.npz", **cut)
    flow = dict(kind="wing", design=False)
    _link_designs([p, q], [item, flow])
    assert flow["designCase"] == 0 and item["flowCase"] == 1
    cut["cell_ids"] = cut["cell_ids"][::-1]
    np.savez(q / "fields.npz", **cut)
    with pytest.raises(ValueError, match="compact meshes"):
        _link_designs([p, q], [item, flow])
    np.savez(p / "binary.npz", **cut)
    with pytest.raises(ValueError, match="original mesh"):
        model(p)


@pytest.mark.parametrize("y", [0.05, 0.061])
def test_wall_view_intersects_csr_transferred_untrimmed_triangles(y):
    mesh = wing(0.08, 0.1, 0.0, (8, 4, 2))
    surface = ProfileSkin(mesh, SimpleNamespace(skin_panels=32, cosine=1.0))
    data = dict(points=mesh.points, **wall_archive(surface))
    static = _decode(_wall_sections(data, y)[0])
    assert_allclose(np.ptp(static[:, 0]), 0.08)
    assert np.ptp(mesh.points[:, 0]) < np.ptp(static[:, 0])
    # Rigid translation and affine pitch-like shear must be transferred to the wall.
    u = np.zeros((2, *mesh.points.shape))
    u[1, :, 2] = 0.001 + 0.12 * mesh.points[:, 0]
    s0, s1 = map(_decode, _wall_sections(dict(data, u=u), y))
    assert_array_equal(static, s0)
    assert_allclose(s1[:, 1], s0[:, 1] + 0.001 + 0.12 * s0[:, 0], atol=2e-9)
    with pytest.raises(ValueError, match="reproduce"):
        _wall_sections(dict(data, wall_map_data=2 * data["wall_map_data"]), y)
    with pytest.raises(ValueError, match="CSR"):
        _wall_sections(dict(data, wall_map_indices=data["wall_map_indices"] + len(mesh.points)), y)


def test_wall_of_single_pitch_spring_section_uses_physical_midspan():
    c = SimpleNamespace(skin_panels=32, cosine=1.0, span_m=0.36, dx=0.002)
    mesh = wing(0.08, c.span_m, 0.0, (8, 1, 2))
    surface = SectionTransfer(c, mesh, lambda m: ProfileSkin(m, c))
    data = dict(points=mesh.points, **wall_archive(surface))
    data["u"] = np.broadcast_to((0, 0, 0.004), (1, *mesh.points.shape))
    contour = _decode(_wall_sections(data, c.span_m / 2, extrusion=(c.span_m, c.dx))[0])
    assert_allclose(np.ptp(contour[:, 0]), 0.08)
    assert_allclose((contour[:, 1].min() + contour[:, 1].max()) / 2, 0.004)
