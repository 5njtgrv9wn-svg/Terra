"""Choice of closure and surface kernel must survive a coupled restart."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute
from terra.study import estimate, section_resolution
from terra.wing import WingCase, _signature, build_wing

WALE = {"sgs": "wale", "cs": 0.0, "cw": 0.5}
HRR = {**WALE, "hrr": "defect", "collision": "recursive"}


def sample(**options):
    path = Path(__file__).resolve().parents[1] / "cases" / "wing-small.json"
    cfg = json.loads(path.read_text())
    cfg.update(steps=8, snapshots=2, checkpoint_every=4, ramp_steps=6, threads=1)
    cfg.update(options)
    return cfg


def model(**options):
    cfg = sample(**options)
    cfg.pop("kind")
    return WingCase(**cfg)


@pytest.mark.parametrize(
    "options",
    [
        {"sgs": "vreman"},
        {"hrr": "defect"},
        {**HRR, "hrr": True},
        {**HRR, "hrr": "constant"},
        {**HRR, "collision": "regularized"},
        {"cw": 0.5},
        {"sgs": "wale", "cs": 0.0},
        {"sgs": "wale", "cw": 0.5},
        {**WALE, "cs": False},
        *[{**WALE, "cw": x} for x in [0, -1, 1.01, 1e-200, True, np.nan, "0.5"]],
        {**WALE, "fine_box": {}},
        {"marker_kernel": "missing"},
        {"marker_kernel": "bao5", "wall": "sharp"},
    ],
)
def test_reject_ambiguous_exterior(options):
    with pytest.raises(ValueError, match="WALE|sgs|closure|diffuse"):
        model(**options)


def test_exterior_signatures_and_cost(tmp_path):
    c = model()
    _, _, solid = build_wing(c)
    legacy = _signature(c, solid)
    for key in ("marker_kernel", "sgs", "cw", "hrr"):
        assert key not in c.flow_options
        assert key not in legacy
    assert _signature(replace(c, sgs="smagorinsky", cw=None), solid) == legacy
    for kernel in ("roma", "linear", "bao5"):
        alt = replace(c, marker_kernel=kernel, **WALE)
        assert alt.flow_options["marker_kernel"] == kernel
        for key, value in WALE.items():
            assert alt.flow_options[key] == value
            assert _signature(alt, solid)[key] == value
        assert _signature(alt, solid) != _signature(replace(alt, cw=0.45), solid)
    cost, new = estimate(sample()), estimate(sample(**WALE))
    assert new["native_grid_bytes"] - cost["native_grid_bytes"] == cost["sites"] * 24
    (tmp_path / "case.json").write_text(json.dumps(sample(**WALE)))
    (tmp_path / "status.json").write_text('{"status":"complete","samples":8,"elapsed_s":4}')
    assert estimate(sample(**WALE), tmp_path)["projected_wall_s"] == 4
    for changes in ({}, {**WALE, "marker_kernel": "bao5"}, {**WALE, "cw": 0.4}):
        with pytest.raises(ValueError, match="pilot"):
            estimate(sample(**changes), tmp_path)


def test_section_width_reports_actual_kernel_support():
    c = model(cells_per_chord=32)
    assert "marker_support_cells" not in section_resolution(
        replace(c, wall="sharp", displaced_mass=False)
    )
    fraction = []
    for rule, width in [("linear", 2), ("roma", 3), ("bao5", 5)]:
        report = section_resolution(replace(c, marker_kernel=rule))
        assert report["marker_support_cells"] == width
        fraction.append(report["chord_fraction_thinner_than_marker_support"])
    assert fraction[1] == report["chord_fraction_thinner_than_3_cells"]
    assert 0 < fraction[0] < fraction[1] < fraction[2] == 1


@pytest.mark.astra
@pytest.mark.parametrize(
    "options",
    [
        {"marker_kernel": "bao5"},
        WALE,
        {**WALE, "marker_kernel": "linear"},
        {**WALE, "marker_kernel": "bao5"},
        {**WALE, "wall": "sharp", "displaced_mass": False},
        HRR,
        {**HRR, "marker_kernel": "bao5"},
        {**HRR, "wall": "sharp", "displaced_mass": False},
    ],
)
def test_exterior_restarts(tmp_path, options):
    astra = pytest.importorskip("astra_les")
    cfg = sample(**options)
    size = estimate(cfg)
    assert (
        astra.Flow.grid_bytes(
            size["shape"],
            size["boundary"],
            sgs=cfg.get("sgs", "smagorinsky"),
            **({"hrr": cfg["hrr"]} if "hrr" in cfg else {}),
        )
        == size["native_grid_bytes"]
    )
    full, first, rest = (tmp_path / d for d in ("full", "first", "rest"))
    score = execute(cfg, full)
    execute(dict(cfg, steps=4), first)
    if "hrr" in cfg:
        assert 0 < score["peak_mean_hrr_weight"] < score["max_hrr_weight"] < 1
        with pytest.raises(ValueError, match="incompatible"):
            execute(dict(cfg, hrr=None), tmp_path / "no-blend", restart=first / "restart")
    else:
        assert "peak_mean_hrr_weight" not in score
    execute(cfg, rest, restart=first / "restart")
    with np.load(full / "fields.npz") as a, np.load(rest / "fields.npz") as b:
        assert a["nu_sgs"][-1].max() > 0
        for key in ("u", "v", "a", "force", "pressure", "nu_sgs"):
            np.testing.assert_array_equal(a[key][-1], b[key][-1])
    changed = dict(cfg, cw=0.4) if "cw" in options else dict(cfg, marker_kernel="roma")
    with pytest.raises(ValueError, match="incompatible"):
        execute(changed, tmp_path / "other", restart=first / "restart")


def test_hybrid_restart_cost_and_matching_pilot(tmp_path):
    cfg = sample(**HRR)
    a, b = estimate(cfg), estimate(dict(cfg, hrr=None))
    n = a["sites"]
    assert a["native_grid_bytes"] - b["native_grid_bytes"] == 16 * n
    assert a["peak_checkpoint_disk_bytes"] - b["peak_checkpoint_disk_bytes"] == 16 * n
    assert a["hrr_checkpoint_bytes"] == 8 * n
    c = model(**HRR)
    solid = build_wing(c)[2]
    assert _signature(c, solid)["hrr"] == "defect"
    assert "hrr" not in _signature(replace(c, hrr=None), solid)
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    (tmp_path / "status.json").write_text('{"status":"complete","samples":8,"elapsed_s":4}')
    with pytest.raises(ValueError, match="pilot"):
        estimate(dict(cfg, hrr=None), tmp_path)
