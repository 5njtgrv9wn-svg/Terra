"""Physical-time coupling with a finite-deformation clamped wing."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute
from terra.finite import Finite
from terra.loads import load_path
from terra.statics import finite_fields
from terra.wing import WingCase, build_wing


def config():
    cfg = json.loads((Path(__file__).parents[1] / "cases" / "wing-small.json").read_text())
    return dict(
        cfg,
        mechanics="finite",
        enrich=2,
        modes=5,
        shape=[6, 9, 4],
        steps=120,
        ramp_steps=40,
        snapshots=4,
        threads=1,
        boundary="radiation",
        collision="recursive",
        checkpoint_every=60,
    )


def test_wing_uses_compatible_reference():
    cfg = config()
    cfg.pop("kind")
    c = WingCase(**cfg)
    _, _, solid = build_wing(c)
    assert not solid.enhanced
    assert c.flow_options["collision"] == "recursive"
    assert c.flow_options["boundary"] == "radiation"
    _, k = Finite(solid).tangent(np.zeros_like(solid.points))
    assert abs((solid.K - k).data).max(initial=0.0) < 1e-11 * abs(k.data).max()
    with pytest.raises(ValueError, match="enrich"):
        WingCase(**dict(cfg, mechanics="linear"))
    with pytest.raises(ValueError, match="clamped"):
        WingCase(**dict(cfg, mount={}))
    with pytest.raises(ValueError, match="collision"):
        WingCase(**dict(cfg, collision="unsupported"))


@pytest.mark.astra
def test_enriched_finite_wing_work_stress_and_restart(tmp_path):
    pytest.importorskip("astra_les")
    cfg = config()
    params = {k: v for k, v in cfg.items() if k != "kind"}
    _, _, solid = build_wing(WingCase(**params))
    whole = tmp_path / "whole"
    score = execute(cfg, whole)
    assert score["max_ratio"] <= 1.0 and score["peak_tip_m"] > 1e-5
    meta = json.loads((whole / "metadata.json").read_text())
    assert len(meta["ritz_frequencies_Hz"]) == 8
    assert meta["enhanced_strain"] is False
    history = np.genfromtxt(whole / "history.csv", names=True, delimiter=",")
    assert max(abs(history["energy_error_J"])) < 1e-4 * max(
        history["elastic_J"] + history["kinetic_J"]
    )
    with np.load(whole / "fields.npz") as data:
        fields, _ = finite_fields(Finite(solid).gauss(data["u"][-1]))
        np.testing.assert_allclose(fields.peak_von_mises, data["peak_von_mises"][-1])
        assert fields.energy.sum() == pytest.approx(history["elastic_J"][-1], rel=1e-7)
    trace = load_path(whole, modes=True)
    assert trace["static_coverage"]["modes"] == 8
    assert 0.95 < trace["static_coverage"]["aggregate_work_fraction"] <= 1 + 1e-10
    assert "second_piola_Pa" in (whole / "last.vtu").read_text()
    first = tmp_path / "first"
    rest = tmp_path / "rest"
    execute(dict(cfg, steps=60), first)
    execute(cfg, rest, restart=first / "restart")
    with np.load(whole / "fields.npz") as a, np.load(rest / "fields.npz") as b:
        for key in ("u", "v", "a", "force", "pressure", "nu_sgs", "energy_density"):
            np.testing.assert_array_equal(a[key][-1], b[key][-1])
    for name, change in (
        ("enrichment", dict(enrich=1)),
        ("boundary", dict(boundary="open")),
        ("collision", dict(collision="regularized")),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            execute(dict(cfg, **change), tmp_path / name, restart=first / "restart")
