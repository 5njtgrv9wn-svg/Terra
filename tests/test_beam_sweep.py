"""The installed sweep command must work on a fresh, independently chosen cantilever."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from terra.beam_sweep import (
    LOAD_CHANNELS,
    classify,
    compare_rows,
    mac,
    modal_shape,
    schedule,
    signature,
)
from terra.cli import execute, main, parser
from terra.sweep import sweep
from tools.beam_study import case


def test_mode_tracking_uses_dry_mass_and_is_phase_invariant():
    t = np.arange(3001) * 0.0004
    phi = np.array([1, 1j, 2 + 0.5j])
    fit = dict(frequency_Hz=11.0, growth_per_s=-0.8, descriptive=True)
    q = np.real(np.exp((-0.8 + 2j * np.pi * 11) * t[:, None]) * phi) + 0.2 + 0.01 * t[:, None]
    m = np.diag([0.5, 0.8, 3])
    result = modal_shape(t, q, fit)
    assert mac(phi, result, m) == pytest.approx(1.0)
    assert mac(-2j * phi, result, m) == pytest.approx(1.0)
    assert mac(np.zeros(3), result, m) is None
    assert mac(None, result, m) is None
    assert modal_shape(t, q, dict(fit, descriptive=False)) is None
    x, y = np.array([1.0, 1.0]), np.array([1.0, 0.0])
    assert mac(x, y, m[:2, :2]) == pytest.approx(0.5 / 1.3)


def test_never_interpolate_through_a_failed_test_or_a_different_mode():
    def row(u, g):
        fit = dict(frequency_Hz=12.0, growth_per_s=g)
        window = dict(fits=dict(twist_deg=fit))
        return dict(speed_m_s=u, direction="growth" if g > 0 else "decay", windows=[window] * 3)

    a, b = row(8, -0.3), row(10, 0.1)
    f = [np.array([1.0, 0.0])] * 3
    h = [np.array([0.0, 1.0])] * 3
    adjacent, brackets = compare_rows([a, b], [f, f], np.eye(2))
    assert adjacent[0]["matched"]
    assert brackets[0]["window_secants_m_s"] == pytest.approx([9.5] * 3)
    for code in [h, [*f[:2], None]]:
        assert not compare_rows([a, b], [f, code], np.eye(2))[1]
    assert not compare_rows(
        [a, dict(a, speed_m_s=9, direction="uncertain"), b], [f, f, f], np.eye(2)
    )[1]
    b["windows"][0]["fits"]["twist_deg"]["frequency_Hz"] = 18.0
    assert not compare_rows([a, b], [f, f], np.eye(2))[1]


def test_net_energy_declines_despite_positive_fluid_work():
    starts = (0.35, 0.55, 0.75)
    fit = dict(
        frequency_Hz=10.0,
        growth_per_s=-0.1,
        cycles=7,
        relative_fit_error=0.01,
        at_bound=False,
        descriptive=True,
    )
    mode = dict(fit, relative_norm=dict.fromkeys(LOAD_CHANNELS, 0.98))
    pole = dict(rank=4, oscillatory=[mode], relative_fit_error=dict.fromkeys(LOAD_CHANNELS, 0.01))
    ext = dict(
        total_J=0.2,
        energy_change_J=-0.1,
        relative_balance_error=1e-12,
        work_over_twice_integrated_energy_per_s=0.2,
        twice_integrated_energy_Js=1.0,
    )
    windows = [
        dict(
            start_s=s,
            end_s=1.5,
            fits=dict(tip_z_m=fit, twist_deg=fit),
            twist_crests=dict(fit, pairs=8, log_error=0.01),
            modes=dict(fits=[pole]),
            work=dict(damping_J=0.3, dt_s=0.001, exterior_estimate=ext),
        )
        for s in starts
    ]
    row = classify(windows, 0.002, starts, 1.5)
    assert row["direction"] == "decay"
    assert row["checks"][0]["net_J"] == pytest.approx(-0.1)
    assert row["checks"][0]["energy_per_s"] == pytest.approx(-0.1)
    windows[0]["work"]["damping_J"] = 0
    assert classify(windows, 0.002, starts, 1.5)["direction"] == "uncertain"


def test_physical_windows_must_be_resolved_and_post_pulse():
    p = dict(
        dt=0.001,
        steps=1500,
        speed_m_s=20.0,
        gust_cycles=1,
        gust_frequency_Hz=10.0,
        chord_m=0.3,
        ramp_steps=120,
    )
    cfg = SimpleNamespace(**p)
    rows = [
        (cfg, "key"),
        (SimpleNamespace(**dict(p, dt=0.0005, steps=3000, speed_m_s=40.0, ramp_steps=240)), "key"),
    ]
    assert schedule(rows, 0.3, None) == pytest.approx((0.3, 0.6, 0.9))
    for starts in [
        (0.2, 0.15, 0.6),
        (0.2, 0.3),
        (0.2, 0.20001, 1.49),
        (0, 0.6, 0.9),
        (0.3, 0.5, 0.5),
        (0.3, 0.5, np.nan),
    ]:
        with pytest.raises(ValueError):
            schedule(rows, None, starts)
    with pytest.raises(ValueError, match="one run"):
        schedule([rows[0]] * 2, None, None)
    with pytest.raises(ValueError, match="mismatched"):
        schedule([rows[0], (rows[1][0], "other")], None, None)
    with pytest.raises(ValueError, match="either"):
        schedule(rows, 0.25, (0.25, 0.5, 0.6))
    with pytest.raises(SystemExit):
        parser().parse_args(["sweep", "a", "b", "--starts", ".3", ".5", ".7", "--after", ".3"])


def test_excludes_other_motion_or_forcing(tmp_path):
    cfg = case("sharp", 90, 16, "small")
    for key, value in [("gust_cycles", 0), ("beam_motion", "rotating"), ("kind", "wing")]:
        (tmp_path / "case.json").write_text(json.dumps(dict(cfg, **{key: value})))
        with pytest.raises(ValueError):
            signature(tmp_path)


@pytest.mark.astra
def test_short_live_pulses_must_not_imply_a_flutter_speed(tmp_path):
    pytest.importorskip("astra_les")
    paths = []
    for pct in (90, 100):
        cfg = case("sharp", pct, 10, "small")
        dt = cfg["chord_m"] * 0.06 / (10 * cfg["speed_m_s"])
        cfg.update(
            steps=round(0.049 / dt),
            ramp_steps=round(0.004 / dt),
            snapshots=3,
            shape=[10, 12, 2],
            clearance=[1, 1, 0.8, 1],
            gust_frequency_Hz=200.0,
            modal_damping=0.01,
        )
        path = tmp_path / str(pct)
        execute(cfg, path)
        paths.append(path)
    report = tmp_path / "report.json"
    assert (
        main(
            [
                "sweep",
                *map(str, reversed(paths)),
                "--starts",
                ".032",
                ".036",
                ".04",
                "--out",
                str(report),
            ]
        )
        == 0
    )
    d = json.loads(report.read_text())
    assert d["brackets"] == []
    assert len(d["rows"]) == 2
    assert all(x["direction"] == "uncertain" and x["issues"] for x in d["rows"])
    assert d["rows"][0]["speed_m_s"] < d["rows"][1]["speed_m_s"]
    assert all(w["work"]["damping_J"] > 0 for r in d["rows"] for w in r["windows"])
    meta = paths[1] / "metadata.json"
    data = json.loads(meta.read_text())
    data["source_sha256"]["wing.py"] = "0" * 64
    meta.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="mismatched"):
        sweep(paths, starts=(0.032, 0.036, 0.04))
