"""Signed cut forces under independent loads and unsteady consistent inertia."""

import base64
import json
import zlib

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.cli import execute, main
from terra.materials import get_material
from terra.mesh import block
from terra.sections import SpanSections, report
from terra.solid import Solid
from terra.viewer import model


@pytest.fixture
def beam():
    mesh = block((0.07, 0.18, 0.03), (4, 6, 2))
    solid = Solid(
        mesh.points, mesh.cells, get_material("al-6061-t6"), mesh.indices[:, 0, :].ravel()
    )
    return mesh, solid


def test_cantilever_three_load_planes_and_torque(beam):
    mesh, s = beam
    sec = SpanSections(s, mesh.shape, axis_xz=(0.035, 0.015))
    end, mid, root, couple = np.zeros((4, *s.points.shape))
    end[mesh.indices[2, -1, 1], 2] = 33
    mid[mesh.indices[2, 3, 1], 2] = -5
    root[mesh.indices[2, 0, 1], 2] = 13
    couple[mesh.indices[[0, 4], -1, 1], 2] = [10, -10]
    force = end + mid + root + couple
    u = s.static(force)
    r = sec.evaluate(u, dict(end=end, mid=mid, root=root, couple=couple))
    y = sec.origins[:, 1]
    expected = np.zeros((6, 6))
    expected[:, 2] = -33 + 5 * (np.arange(6) < 3)
    expected[:, 3] = -33 * (0.18 - y) + 5 * np.maximum(0.09 - y, 0)
    expected[:, 4] = -0.7
    assert_allclose(r["elastic"], expected, atol=2e-9)
    assert_allclose(r["action"], r["required"], atol=2e-9)
    assert_allclose(r["applied_outboard"]["root"], 0, atol=2e-12)
    assert_allclose(r["at_clamp"], [0, 0, 13, 0, 0, 0], atol=2e-12)
    support = s.reactions(u, force)
    assert_allclose(r["clamp"][:3], support.sum(0), atol=1e-9)
    assert_allclose(r["clamp"][3:], np.cross(s.points - sec.origins[0], support).sum(0), atol=1e-9)
    for j in [0, 3, 5]:
        d = sec.detail(r, j)
        for k in ("elastic", "by_layer", "by_chord"):
            assert_allclose(d[k].sum(0), expected[j], atol=2e-9)
        assert_allclose(d["ijk"][:, 1], j)
    for station in [6, 1.5, True, -1]:
        with pytest.raises(ValueError, match="station"):
            sec.detail(r, station)


@pytest.mark.parametrize("enhanced", [False, True, "centered"])
def test_element_scatter_and_dynamic_balance(beam, enhanced):
    mesh, _ = beam
    rng = np.random.default_rng(321)
    base = Solid(
        mesh.points,
        mesh.cells,
        get_material("al-6061-t6"),
        mesh.indices[:, 0, :].ravel(),
        enhanced=enhanced,
    )
    s = base.scaled(*rng.uniform(0.2, 1.0, (2, len(mesh.cells))))
    sec = SpanSections(s, mesh.shape, axis_xz=(0.04, -0.03))
    u, v, a = rng.normal(size=(3, *s.points.shape))
    u *= 1e-8
    v *= 2e-6
    a *= 100
    for vec in (u, v, a):
        vec[s.fixed] = 0.0
    zero = np.zeros_like(u)
    beta = 0.0005
    for alpha in (0.0, 0.45):
        f = s.residual(u, zero, v, a, alpha, beta)
        local = s.element_forces(u, v, a, alpha, beta)
        assembled = zero.copy()
        np.add.at(assembled, s.cells, local.elastic + local.damping + local.inertia)
        assert_allclose(assembled, f, atol=1e-12)
    for bad in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError):
            s.element_forces(u, beta=bad)
    f = s.residual(u, zero, v, a, beta=beta)
    f[s.fixed] = 0
    extra = rng.normal(size=f.shape)
    r = sec.evaluate(u, {"one": f - extra, "two": extra}, v=v, a=a, beta=beta)
    for key in ("cut_inertia", "inertia_outboard", "damping"):
        assert np.linalg.norm(r[key]) > 0.001
    assert_allclose(r["defect"], 0, atol=4e-12)
    assert_allclose(r["clamp"][:3], s.reactions(u, f, v, a, beta=beta).sum(0), atol=2e-12)


def test_invalid_station_geometry_and_maps(beam):
    mesh, s = beam
    with pytest.raises(ValueError, match="original IDs"):
        SpanSections(s, mesh.shape, cell_ids=np.zeros(len(s.cells), dtype=int))
    with pytest.raises(ValueError, match="structured"):
        SpanSections(s, mesh.shape, node_ids=mesh.indices[::-1].ravel())
    with pytest.raises(ValueError, match="structured"):
        SpanSections(s, mesh.shape, cell_ids=np.arange(len(mesh.cells))[::-1])
    with pytest.raises(ValueError, match="moment"):
        SpanSections(s, mesh.shape, axis_xz=(0, np.nan))
    x = mesh.points.copy()
    x[1, 1] += 0.0001
    moved = Solid(x, mesh.cells, get_material("al-6061-t6"), s.fixed)
    with pytest.raises(ValueError, match="planar"):
        SpanSections(moved, mesh.shape)
    cuts = SpanSections(s, mesh.shape)
    with pytest.raises(ValueError, match="at least"):
        cuts.evaluate(x, {})
    with pytest.raises(ValueError, match="applied forces"):
        cuts.evaluate(x, dict(bad=x[:-1]))


@pytest.mark.astra
@pytest.mark.parametrize("modes", [0, 4])
def test_coupled_archive_and_bad_pressure_split(tmp_path, modes):
    pytest.importorskip("astra_les")
    from tools.pocket_check import inputs

    case = dict(inputs(), kind="wing", steps=10, snapshots=4, ramp_steps=6, modes=modes)
    folder = tmp_path / "flow"
    execute(case, folder)
    out = tmp_path / "cuts.json"
    assert main(["sections", str(folder), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert (
        data["step"]
        == max(data["root_history"], key=lambda row: abs(row["elastic_bending_Nm"]))["step"]
    )
    assert set(data["applied_outboard"]) == {"outer", "front", "aft"}
    peak = max(row["max_force_defect_N"] for row in data["root_history"])
    if modes:
        assert peak > 1e-7 and "Projected" in data["equilibrium"]
    else:
        assert peak < 1e-8
    chosen = report(folder, step=10, station=4)
    assert chosen["step"] == 10
    assert chosen["station"]["index"] == 4
    assert_allclose(chosen["station"]["by_layer"].sum(0), chosen["elastic"][4], atol=1e-12)

    # Probe the same station, including voids, via the compressed offline page.
    def decode(a):
        dtype = {"f": "<f4", "u": "<u4"}[a["type"]]
        return np.frombuffer(zlib.decompress(base64.b64decode(a["z"])), dtype).reshape(a["shape"])

    assert "sections" not in model(folder)
    page = model(folder, section_forces=True)
    stations = decode(page["sections"]["station"])
    layers = decode(page["sections"]["layer"])
    assert_allclose(page["sections"]["y"], 1000 * chosen["origins_m"][:, 1])
    fields = [f for f in page["fields"] if "section" in f]
    assert [f["unit"] for f in fields] == ["mN·m", "mN·m", "mN"]
    for column, field in zip((3, 4, 2), fields):
        values = decode(field["values"])[-1]
        totals = decode(field["section"]["totals"])[-1]
        grouped = decode(field["section"]["layers"])[-1]
        assert_allclose(totals, 1e3 * chosen["elastic"][:, column], rtol=2e-7)
        assert_allclose(grouped[4], 1e3 * chosen["station"]["by_layer"][:, column], rtol=2e-7)
        reconstructed = np.zeros_like(grouped, dtype=float)
        np.add.at(reconstructed, (stations, layers), values)
        assert_allclose(grouped, reconstructed, atol=3e-7 * np.abs(values).max(), rtol=1e-6)
    dest = tmp_path / "cuts.html"
    assert main(["view", str(folder), "--section-forces", "--out", str(dest)]) == 0
    assert "spanStation" in dest.read_text()
    with pytest.raises(ValueError, match="saved step"):
        report(folder, step=2)
    path = folder / "pocket-front.npz"
    with np.load(path, allow_pickle=False) as archive:
        altered = dict(archive)
    altered["force"][1, 1, 1] += 0.0001
    np.savez(path, **altered)
    with pytest.raises(ValueError, match="pressure contributions"):
        report(folder)
