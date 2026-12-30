"""Recorded sections and fields for nonlinear bending in the portable viewer."""

import base64
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.cli import execute
from terra.viewer import model

CASES = Path(__file__).parents[1] / "cases"


def floats(row):
    packed = row["values"]
    assert packed["type"] == "f"
    raw = zlib.decompress(base64.b64decode(packed["z"]))
    return np.frombuffer(raw, dtype="<f4").reshape(packed["shape"])


@pytest.mark.astra
@pytest.mark.parametrize("kind", ["blade", "square-flag"])
def test_section_follows_physical_displacements(tmp_path, kind):
    cfg = json.loads((CASES / (kind + ".json")).read_text())
    sheet = kind == "square-flag"
    if sheet:
        cfg.update(cells_per_length=8, plate_cells=8, box=[2, 4, 3, 3])
    else:
        cfg.update(cells_per_width=4)
    cfg.update(steps=12, snapshots=4, ramp_steps=100, threads=1)
    path = tmp_path / kind
    execute(cfg, path)
    data = model(path)
    flow = data["flow"]
    assert flow["openContour"] == sheet
    assert data["timeUnit"] == "s"
    with np.load(path / "fields.npz") as f:
        points = f["points"]
        contour = np.asarray(flow["section"])
        a = flow["blend"]
        assert_allclose(
            points[contour[0], 1] * (1 - a) + points[contour[1], 1] * a, flow["y"], atol=1e-13
        )
        assert len(data["times"]) == len(f["step"]) == 4
        assert data["times"][-1] == pytest.approx(data["series"][0]["time"][-1])
        pressure = f["pressure"] if sheet else np.where(f["solid_mask"], 0, f["pressure_Pa"])
        assert_allclose(floats(flow["fields"][1]), pressure, rtol=1e-6)
        if sheet:
            z = f["u"][:, f["faces"], 2].mean(axis=2)
            assert_allclose(floats(data["fields"][0]), z, rtol=1e-6)
            xx, yy, xy = np.moveaxis(f["stress_Pa"], -1, 0)
            expected = np.sqrt(xx**2 - xx * yy + yy**2 + 3 * xy**2).max(axis=-1)
            assert_allclose(floats(data["fields"][-1]), expected, rtol=1e-6)
        else:
            assert_allclose(floats(data["fields"][2]), f["elastic_J"], rtol=1e-6)


@pytest.mark.astra
@pytest.mark.parametrize("rigid", [False, True])
def test_prescribed_root_and_midspan_interpolation(tmp_path, rigid):
    from terra.study import estimate

    cfg = json.loads((CASES / "plunge-pilot.json").read_text())
    cfg.update(steps=8, snapshots=3, wall_cells=[16, 25], rigid=rigid)
    path = tmp_path / "pulse"
    execute(cfg, path)
    data = model(path)
    assert data["kind"] == "plunge" and data["timeUnit"] == "s"
    flow = data["flow"]
    assert flow["openContour"] and flow["blend"] == 0.5
    assert estimate(cfg, path)["projected_wall_s"] > 0
    with np.load(path / "fields.npz") as a:
        section = np.asarray(flow["section"])
        assert_allclose(a["points"][section, 1].mean(axis=0), flow["y"], atol=1e-14)
        z = a["u"][:, a["faces"], 2].mean(axis=2)
        root = a["u"][:, 0, 2]
        assert_allclose(floats(data["fields"][0]), 1e3 * (z - root[:, None]), atol=1e-10)
        assert_allclose(floats(data["fields"][2]), a["elastic_J"], rtol=1e-6)
        assert_allclose(floats(flow["fields"][1]), a["pressure"], rtol=1e-6)
        assert_allclose(floats(flow["fields"][2]), a["velocity"][..., 2], rtol=1e-6)
        assert data["series"][0]["time"][-1] == pytest.approx(data["times"][-1])
        assert bool(np.any(floats(data["fields"][0]))) != rigid
