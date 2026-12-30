"""Require identical initial releases and use all preselected response intervals."""

import json

import numpy as np
import pytest

from tools.beam_duration import BLOCKS, WIDTH, generate, inputs, prefix
from tools.beam_growth import decision
from tools.beam_study import STARTS


def test_clocks_and_single_changed_parameter(tmp_path):
    generate(tmp_path / "cases", [91, 92], 16)
    for speed in [91, 92]:
        path = tmp_path / f"cases/cantilever-sharp-{speed}-16-small-long.json"
        c, d = inputs(speed)
        assert d == json.loads(path.read_text()) == dict(c, steps=c["steps"] * BLOCKS)
        dt = d["chord_m"] / d["cells_per_chord"] * d["lattice_speed"] / d["speed_m_s"]
        assert abs(dt * d["steps"] - BLOCKS * WIDTH) < 1e-12
    with pytest.raises(ValueError, match="distinct"):
        generate(tmp_path / "bad", [91, 91], 16)
    with pytest.raises(ValueError, match="clock"):
        inputs(91, 17)


def _stub(p, n):
    p.mkdir()
    cfg = dict(steps=n)
    (p / "case.json").write_text(json.dumps(cfg))
    (p / "status.json").write_text(json.dumps(dict(status="complete", samples=n)))
    (p / "metadata.json").write_text(
        json.dumps(dict(astra={"wall": 1}, source_sha256={"a": "1"}, astra_sha256={"b": "1"}))
    )
    (p / "history.csv").write_text("step\n" + "".join(f"{i + 1}\n" for i in range(n)))
    series = {k: np.arange(n + 1) for k in ("t", "q", "qv", "qa", "Q")}
    np.savez(
        p / "coordinates.npz",
        **series,
        **{k: np.eye(2) for k in ("dry_M", "M_displaced", "K", "C")},
    )
    return cfg


@pytest.mark.parametrize(
    "problem", ["t", "q", "Q", "dry_M", "history", "metadata", "status", "case"]
)
def test_prefix_is_mandatory(tmp_path, problem):
    a, b = tmp_path / "short", tmp_path / "extended"
    cfg = _stub(a, 8), _stub(b, 24)
    assert prefix(a, b, cfg)["steps"] == 8
    if problem == "history":
        p = b / "history.csv"
        p.write_text(p.read_text().replace("4\n", "9\n"))
    elif problem in ("metadata", "status", "case"):
        p = b / (problem + ".json")
        item = json.loads(p.read_text())
        item[dict(metadata="astra", status="samples", case="steps")[problem]] = 0
        p.write_text(json.dumps(item))
    else:
        p = b / "coordinates.npz"
        with np.load(p) as f:
            fields = dict(f)
        fields[problem].flat[-1 if problem == "dry_M" else 8] += 1
        np.savez(p, **fields)
    with pytest.raises(ValueError):
        prefix(a, b, cfg)


def test_decision_later_intervals_keep_the_original_criteria():
    from tools.beam_growth import LOAD_CHANNELS

    g = -0.12
    windows = []
    for start in STARTS:
        fit = dict(
            descriptive=True,
            cycles=6,
            frequency_Hz=10.0,
            growth_per_s=g,
            at_bound=False,
            relative_fit_error=0.02,
        )
        pole = dict(fit, relative_norm=dict.fromkeys(LOAD_CHANNELS, 0.85))
        modes = dict(
            fits=[
                dict(
                    rank=4,
                    oscillatory=[pole],
                    relative_fit_error=dict.fromkeys(LOAD_CHANNELS, 0.01),
                )
            ]
        )
        exterior = dict(
            work_over_twice_integrated_energy_per_s=g,
            relative_balance_error=1e-13,
            energy_change_J=-0.1,
            total_J=-0.1,
        )
        windows.append(
            dict(
                start_s=start + 3,
                end_s=4.5,
                fits=dict(twist_deg=fit, tip_z_m=fit.copy()),
                twist_crests=dict(fit, pairs=6, log_error=0.01),
                modes=modes,
                work=dict(exterior_estimate=exterior, dt_s=1e-4),
            )
        )
    assert decision(windows, 0.001, offset_s=3)["direction"] == "decay"
    windows[0]["fits"]["tip_z_m"]["descriptive"] = False
    assert decision(windows, 0.001, offset_s=3)["direction"] == "uncertain"
    for offset in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            decision(windows, 0.001, offset_s=offset)
