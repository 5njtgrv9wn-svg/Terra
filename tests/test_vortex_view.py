"""The vortex viewer uses a zero-thickness sheet and actual recorded histories."""

import base64
import csv
import json
import zlib

import numpy as np
import pytest

from terra.mesh import block
from terra.viewer import model, write_viewer


def _decode(field):
    kind = {"f": "<f4", "u": "<u4", "i": "<i4"}[field["type"]]
    return np.frombuffer(zlib.decompress(base64.b64decode(field["z"])), kind).reshape(
        field["shape"]
    )


def _write(folder, **records):
    for key, value in records.items():
        (folder / (key + ".json")).write_text(json.dumps(value))


def _vortex(folder, snapshots=(0, 2, 4)):
    folder.mkdir()
    _write(
        folder,
        status=dict(status="complete"),
        case=dict(kind="vortex"),
        metadata=dict(
            speed_m_s=160.0,
            chord_m=1.0,
            span_m=2.0,
            mirror_root=False,
            geometry="Hex8 modes",
            chord_panels=1,
            span_panels=2,
            wake_chords=15,
        ),
        summary=dict(
            neutral=dict(speed_m_s=175.3, omega_rad_s=22 * np.pi),
            pole=dict(growth_per_s=-0.85, omega_rad_s=21 * np.pi),
        ),
    )
    xyz = np.array([[x, y, 0.0] for x in (0, 1) for y in (0, 1, 2)])
    cells = np.array([[0, 3, 4, 1], [1, 4, 5, 2]])
    u = np.zeros((3, len(xyz), 3))
    u[:, :, 2] = np.array([1.0, 0.0, -2.0])[:, None] * xyz[:, 1] * 0.001
    fields = dict(
        points=xyz,
        cells=cells,
        time_s=np.asarray(snapshots) * 0.001,
        u=u,
        lift_Pa=np.array([[-12.0, 1.0], [2.0, 4.0], [3.0, -5.0]]),
        circulation_m2_s=np.array([[-1.0, 0.5], [0.0, 0.2], [0.8, -0.3]]),
    )
    np.savez(folder / "fields.npz", **fields)
    with (folder / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "step,time_s,tip_z_m,tip_pitch_deg,lift_N,kinetic_J,elastic_J,work_J,energy_error_J".split(
                ","
            )
        )
        for i in range(snapshots[-1] + 1):
            writer.writerow([i, 0.001 * i, 0.002 - 0.0015 * i, i / 3, -11 + i, i, 2, -i, 1e-19 * i])
    return fields


def test_vortex_panel_topology_units_signs_and_metadata(tmp_path):
    folder = tmp_path / "release"
    saved = _vortex(folder)
    result = model(folder)
    assert result["kind"] == "vortex" and result["title"] == "Linear vortex lattice"
    assert result["description"] == "Hex8 modes · 1 × 2 panels · no mirror"
    assert not result["material"] and not result["design"]
    assert "neighbor" not in result and "flow" not in result
    assert result["times"] == [0, 2, 4] and result["timeUnit"] == "ms"
    for key in ("points", "cells", "u"):
        np.testing.assert_allclose(_decode(result[key]), saved[key])
    assert result["peakMovement"] == pytest.approx(0.004)
    assert [f["unit"] for f in result["fields"]] == ["Pa", "m²/s", "mm"]
    assert all(f["diverging"] for f in result["fields"])
    lift, circulation, dz = [_decode(f["values"]) for f in result["fields"]]
    np.testing.assert_allclose(lift, saved["lift_Pa"])
    np.testing.assert_allclose(circulation, saved["circulation_m2_s"])
    np.testing.assert_allclose(dz, [[0.5, 1.5], [0, 0], [-1, -3]])
    details = dict(result["facts"])
    assert details["Neutral frequency"] == "11 Hz"
    assert details["Pole frequency"] == "10.5 Hz"
    assert details["Pole growth rate"] == "-0.85 s⁻¹"
    histories = result["series"]
    assert [s["unit"] for s in histories] == ["mm", "°", "N", "J", "J", "J", "J"]
    assert histories[0]["time"] == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(histories[0]["y"], [2, 0.5, -1, -2.5, -4])
    assert histories[2]["y"][0] == -11
    assert histories[5]["y"][-1] == -4
    assert histories[6]["y"][-1] == 4e-19


def test_vortex_dense_histories_keep_saved_times_and_allow_missing_poles(tmp_path):
    folder = tmp_path / "release"
    _vortex(folder, snapshots=(0, 2503, 6000))
    _write(folder, summary=dict(neutral=None, pole=None))
    result = model(folder)
    assert "Pole frequency" not in dict(result["facts"])
    for line in result["series"]:
        assert len(line["time"]) < 6001
        for time in result["times"]:
            assert time in line["time"]


def test_damping_work_and_unconfirmed_neutral_crossing(tmp_path):
    folder = tmp_path / "release"
    _vortex(folder)
    summary = json.loads((folder / "summary.json").read_text())
    _write(folder, summary=dict(summary, decay_to_growth_below_divergence=False))
    path = folder / "history.csv"
    lines = path.read_text().splitlines()
    path.write_text(lines[0] + ",damping_J\n" + "".join(line + ",1e-8\n" for line in lines[1:]))
    result = model(folder)
    assert "not confirmed" in result["condition"]
    assert result["series"][-2]["title"] == "Damping loss per step"
    assert result["series"][-2]["y"] == [1e-8] * 5


def test_quad_and_brick_share_one_standalone_viewer(tmp_path):
    folder = tmp_path / "release"
    _vortex(folder)
    solid = tmp_path / "block"
    solid.mkdir()
    _write(
        solid,
        status=dict(status="complete"),
        case=dict(kind="solid"),
        metadata=dict(mass_kg=1),
        summary=dict(peak_von_mises_Pa=1.0, max_displacement_m=0),
    )
    (solid / "history.csv").write_text("step\n0\n")
    grid = block((1, 1, 1), (1, 1, 1))
    np.savez(
        solid / "fields.npz",
        points=grid.points,
        cells=grid.cells,
        u=np.zeros((1, *grid.points.shape)),
        step=[0],
        peak_von_mises=np.ones((1, 1)),
        energy_density=np.ones((1, 1)),
    )
    dest = tmp_path / "cases.html"
    write_viewer([folder, solid], dest)
    html = dest.read_text()
    raw = html.split('id="data">')[1].split("</script>")[0]
    sheet, brick = json.loads(raw)["models"]
    assert sheet["cells"]["shape"] == [2, 4] and "neighbor" not in sheet
    assert brick["cells"]["shape"] == [1, 8]
    np.testing.assert_array_equal(_decode(brick["neighbor"]), -1)
    assert all("stress" not in f["label"].lower() for f in sheet["fields"])
    assert brick["fields"][0]["label"] == "Peak von Mises"


@pytest.mark.parametrize(
    "name,invalid",
    [
        ("cells", np.zeros((2, 8), dtype=int)),
        ("cells", np.array([[0, 1, 2, 3], [0, 1, 2, 6]])),
        ("time_s", [0, 0.001, 0.001]),
        ("lift_Pa", np.zeros((3, 3))),
        ("u", np.zeros((2, 6, 3))),
        ("circulation_m2_s", np.full((3, 2), np.nan)),
    ],
)
def test_invalid_vortex_data_rejected_before_rendering(tmp_path, name, invalid):
    folder = tmp_path / "release"
    data = _vortex(folder)
    data[name] = invalid
    np.savez(folder / "fields.npz", **data)
    with pytest.raises(ValueError, match="vortex|non-finite"):
        model(folder)
