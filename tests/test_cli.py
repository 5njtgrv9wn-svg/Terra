import json
import xml.etree.ElementTree as xml
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute, main, read_case
from terra.mesh import block
from terra.study import estimate
from terra.viewer import model

CASES = Path(__file__).resolve().parents[1] / "cases"


def test_reference_traction_and_true_stress_at_finite_extension(tmp_path):
    stretch = 1.08
    green = (stretch**2 - 1) / 2
    E = 1.0e5
    traction = stretch * E * green
    case = dict(
        kind="solid",
        geometry=dict(type="block", size=[2.0, 1.0, 1.0], shape=[3, 2, 2]),
        material=dict(id="stvk-test", model="isotropic", si=dict(density=300.0, E=E, nu=0.0)),
        supports={"x-": "xyz"},
        loads=[dict(patch="x+", force_N=[traction, 0, 0])],
        formulation="stvk",
        load_steps=3,
    )
    out = tmp_path / "bar"
    summary = execute(case, out)
    assert summary["elastic_energy_J"] == pytest.approx(E * green**2)
    np.testing.assert_allclose(summary["net_moment_Nm"], 0.0, atol=1.0e-6)
    np.testing.assert_allclose(summary["reaction_N"], [-traction, 0, 0], atol=1e-6)
    with np.load(out / "fields.npz") as data:
        np.testing.assert_allclose(data["strain"][0, :, 0], green)
        np.testing.assert_allclose(data["stress"][0, :, 0], traction)
        np.testing.assert_allclose(data["second_piola_Pa"][:, 0], E * green)
    root = xml.parse(out / "last.vtu")
    assert root.find(".//DataArray[@Name='cauchy_Pa']") is not None
    assert root.find(".//DataArray[@Name='green_strain']") is not None
    with pytest.raises(ValueError, match="dry modes"):
        execute(dict(case, modes=1), tmp_path / "bad")


def test_cli_static_view_and_no_overwrite(tmp_path, capsys):
    folder = tmp_path / "structure"
    args = ["run", str(CASES / "cantilever.json"), "--out", str(folder)]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["max_displacement_m"] > 0.0
    assert result["external_virtual_work_J"] == pytest.approx(2 * result["elastic_energy_J"])
    np.testing.assert_allclose(result["reaction_N"], [0, 0, 10], atol=1.0e-6)
    assert len(result["frequencies_Hz"]) == 5
    assert main(args) == 1
    with np.load(folder / "fields.npz", allow_pickle=False) as z:
        root = xml.parse(folder / "last.vtu").find("./UnstructuredGrid/Piece")
        assert int(root.get("NumberOfCells")) == len(z["cells"])
        assert int(root.get("NumberOfPoints")) == len(z["points"])
        stress = root.find("./CellData/DataArray[@Name='stress_Pa']")
        assert stress.get("NumberOfComponents") == "6"
        np.testing.assert_allclose(np.fromstring(stress.text, sep=" "), z["stress"].ravel())
    payload = model(folder)
    assert len(payload["fields"]) == 3
    output = tmp_path / "case.html"
    args = ["view", str(folder), "--out", str(output)]
    assert main(args) == 0
    assert main(args) == 1
    assert "structure" in output.read_text() and "__TERRA_" not in output.read_text()


def test_custom_mesh_file_and_bad_cases(tmp_path):
    mesh = block([1.0, 1.0, 1.0], [2, 1, 1])
    src = tmp_path / "mesh.npz"
    f = np.zeros_like(mesh.points)
    f[mesh.nodes("x+"), 0] = 2.5
    np.savez(
        src,
        points=mesh.points,
        cells=mesh.cells,
        force_N=f,
        fixed=mesh.nodes("x-"),
        material_ids=["al-6061-t6", "al-6061-t6"],
    )
    case = {"kind": "solid", "geometry": "npz"}
    result = execute(case, tmp_path / "npz", source=src)
    assert result["applied_N"][0] == pytest.approx(10.0)
    dest = tmp_path / "missing"
    with pytest.raises(ValueError, match="source"):
        execute(case, dest)
    assert json.loads((dest / "status.json").read_text())["status"] == "failed"
    with pytest.raises(ValueError, match="completed"):
        model(dest)
    for text in ('{"kind":"x", "kind":"y"}', '{"kind":NaN}', "[]", "{}"):
        path = tmp_path / "bad.json"
        path.write_text(text)
        with pytest.raises(ValueError):
            read_case(path)


def test_material_commands(capsys):
    assert main(["materials", "--show", "al-6061-t6"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == "al-6061-t6"
    assert main(["materials", "--crystals", "--json", "missing-record"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_sizing_and_bad_gust(tmp_path):
    c = read_case(CASES / "wing.json")
    size = estimate(c)
    assert size["reynolds"] == pytest.approx(40000)
    assert size["sites"] == 97 * 64 * 48
    assert size["chord_transits"] == pytest.approx(30.0)
    assert size["duration_s"] == pytest.approx(0.32)
    assert size["checkpoint_populations_bytes"] == size["sites"] * 160
    assert estimate(read_case(CASES / "wing-rigid.json"))["reynolds"] == pytest.approx(1000)
    with pytest.raises(ValueError, match="Nyquist"):
        estimate(dict(c, gust_frequency_Hz=1.0e7))
    (tmp_path / "status.json").write_text(
        json.dumps(dict(status="complete", samples=10, elapsed_s=2.0))
    )
    (tmp_path / "case.json").write_text(json.dumps(dict(c, steps=10)))
    assert estimate(c, tmp_path)["projected_wall_s"] == 1600
    with pytest.raises(ValueError, match="matching"):
        estimate(dict(c, threads=1), tmp_path)


def test_short_tube_and_sleeve_fields(tmp_path):
    c = read_case(CASES / "tube.json")
    c.update(shape=[1, 8, 3], steps=7, snapshots=3)
    dest = tmp_path / "tube"
    summary = execute(c, dest)
    assert summary["worst_accepted_ratio"] <= 1.0
    state = model(dest)
    assert state["timeUnit"] == "µs" and len(state["times"]) == 3
    assert state["pressure"]["shape"] == [3, 2, 3]


def test_energy_distribution_and_location(tmp_path):
    from terra.loads import _volume_share, load_path

    assert _volume_share(np.ones(3), np.array([0.1, 0.8, 0.1]), 0.5) == pytest.approx(0.5)
    assert _volume_share(np.array([0.0, 2.0]), np.array([0.8, 0.2]), 0.9) == pytest.approx(0.18)
    assert _volume_share(np.zeros(3), np.ones(3), 0.9) is None
    dest = tmp_path / "bar"
    mesh = block([1.0, 0.1, 0.1], [4, 2, 2])
    f = mesh.surface("x+").pressure(1000.0)
    src = tmp_path / "bar.npz"
    fixed = np.zeros_like(mesh.points, dtype=bool)
    for i, side in enumerate(["x-", "y-", "z-"]):
        fixed[mesh.nodes(side), i] = True
    np.savez(src, points=mesh.points, cells=mesh.cells, fixed=fixed, force_N=f)
    result = execute(dict(kind="solid", geometry="npz", material="al-6061-t6"), dest, source=src)
    report = load_path(dest)
    assert report["volume_for_half_energy"] == pytest.approx(0.5)
    assert report["mean_elastic_J"] == pytest.approx(result["elastic_energy_J"])
    assert report["highest_stress"]["peak_von_mises_Pa"] == pytest.approx(1000.0)
    assert report["mean_energy_by_material"]["al-6061-t6"]["energy_fraction"] == pytest.approx(1.0)
