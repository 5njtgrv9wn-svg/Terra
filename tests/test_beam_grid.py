import json

import numpy as np
import pytest

from tools.beam_grid import BOX, differences, generate, inputs, match_build
from tools.beam_study import case


@pytest.mark.parametrize("level", [16, 24, 32])
def test_generate_keeps_the_entire_wing_and_external_load_fixed(tmp_path, level):
    base = case("sharp", 90, level, "small")
    out = tmp_path / "configs"
    variants = ["uniform", "box", "shift", "box-shift"]
    generate(out, [90], [level], variants)
    for v in variants:
        k, p, cfg = inputs(level, 90, v)
        assert cfg == json.loads((out / (k + ".json")).read_text())
        assert p == json.loads((out / ("pilot-" + k + ".json")).read_text())
        assert cfg == dict(p, steps=base["steps"], snapshots=121)
        if "box" in v:
            assert cfg.pop("fine_box") == BOX[level]
        if "shift" in v:
            assert cfg.pop("offset_dx") == 0.5
        assert cfg == base
    with pytest.raises(FileExistsError):
        generate(out, [90], [level], variants)
    with pytest.raises(ValueError):
        inputs(40, 90, "box")


def test_build_identity_retains_grid_driver():
    meta = dict(
        source_sha256={"coupling.py": "a"}, astra_sha256={"core": "b", "refined_les.py": "c"}
    )
    y, driver = match_build(meta, True)
    assert driver == "c" and "refined_les.py" in meta["astra_sha256"]
    assert y == match_build(dict(meta, astra_sha256={"core": "b"}), False)[0]
    with pytest.raises(ValueError):
        match_build(meta, False)
    with pytest.raises(ValueError):
        match_build(dict(meta, astra_sha256={}), True)


def test_inlet_and_physical_time_pairing():
    t = np.arange(1, 151) * 0.01
    x = dict(
        time_s=t,
        step=t * 100,
        upstream_z_m_s=t,
        tip_z_m=t,
        twist_deg=t,
        inlet_m_s=3 * t,
        gust_m_s=0 * t,
        CL=t,
        clamp_torsion_Nm=t * 0,
    )
    y = dict(x, twist_deg=np.where(t > 0.8, 2 * t, t))
    a, b, c = differences(x, y)
    assert a["fields"]["twist_deg"]["relative_l2"] == 0
    assert b["fields"]["twist_deg"]["relative_l2"] == 0
    assert c["fields"]["twist_deg"]["relative_l2"] == 1
    assert c["fields"]["clamp_torsion_Nm"]["relative_l2"] is None
    for k in ("gust_m_s", "inlet_m_s", "time_s", "step"):
        with pytest.raises(ValueError):
            differences(x, dict(y, **{k: t - 0.001}))
