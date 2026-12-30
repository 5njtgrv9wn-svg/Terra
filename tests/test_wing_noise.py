"""Distinguish a burst of alternating drag from resolved slow oscillations."""

import numpy as np
import pytest

from tools.wing_noise import bursts, common_band


@pytest.mark.parametrize("m", [400, 800])
def test_common_window_and_one_step_alternation(m):
    dt = 0.02 / m
    t = dt * np.arange(1, 3 * m + 1)
    cd = 0.3 + np.sin(2 * np.pi * 50 * t)
    cd[m : 2 * m : 2] += 0.6
    cd[m + 1 : 2 * m : 2] -= 0.6
    a = bursts(cd, dt)
    assert a["strongest"] == 1
    assert a["length"] == m
    np.testing.assert_allclose(a["time_s"], t[m : 2 * m])
    np.testing.assert_array_equal(a["CD"], cd[m : 2 * m])
    for key in ("high_rms", "odd_minus_even_half"):
        np.testing.assert_allclose([r[key] for r in a["blocks"]], [0, 0.6, 0], atol=1e-14)


def test_broad_band_fluctuation_without_net_odd_even_difference():
    n = 400
    y = 0.15 * np.cos((n // 2 - 1) * (2 * np.pi / n) * np.arange(n))
    r = bursts(y, 0.02 / n)["blocks"][0]
    assert r["lag_one"] < -0.99
    assert r["high_rms"] == pytest.approx(0.15 / np.sqrt(2))
    assert abs(r["odd_minus_even_half"]) < 1e-14


@pytest.mark.parametrize("n", [0, 4, 399, 401, 999])
def test_whole_equal_blocks(n):
    with pytest.raises(ValueError, match="whole blocks"):
        bursts(np.zeros(n), 0.02 / 400)


def test_common_band_edges_and_strided_aliases():
    idx = np.arange(1, 20001)
    y = (-1.0) ** idx + np.cos(0.8 * np.pi * idx)
    y[:6000] += 100
    r = common_band(y, 50e-6)
    assert r["rms_8_to_10_kHz"] == pytest.approx(np.sqrt(1.5))
    assert r["rms_above_10_kHz"] == 0
    assert r["coarse_clock_high_rms"] == pytest.approx([np.sqrt(1.5)])
    t = np.arange(1, 40001) * 25e-6
    z = np.cos(2 * np.pi * 11000 * t)
    r = common_band(z, 25e-6)
    assert r["rms_8_to_10_kHz"] < 1e-11
    assert r["rms_above_10_kHz"] == pytest.approx(np.sqrt(0.5))
    assert r["coarse_clock_high_rms"] == pytest.approx([np.sqrt(0.5)] * 2)
    with pytest.raises(ValueError, match="full"):
        common_band(y, 25e-6)


def test_missing_or_tampered_load_burst_cannot_be_plotted():
    from tools.exterior_study import matrix
    from tools.noise_plot import check, table
    from tools.wing_noise import inputs

    records = dict(after_s=0.3, runs={})
    base = [(k, cfg) for k, cfg, _ in matrix([16], [6], models=["roma", "roma-wale"])]
    for key, cfg in list(inputs()) + base:
        n = cfg["steps"]
        wave = (-1.0) ** np.arange(n)
        records["runs"][key] = dict(
            settings=cfg,
            channels=dict(
                CD=dict(
                    nyquist_Hz=n / 2,
                    mean=0.0,
                    rms_above_80pct_Nyquist=1,
                    variance_share_above_80pct_Nyquist=1,
                    lag_one=-1,
                )
            ),
            bursts=bursts(wave, 1 / n),
        )
    assert "Stationary wall" in table(check(records))
    records["runs"]["noise-wale-fixed"]["bursts"]["CD"][0] += 0.5
    with pytest.raises(ValueError, match="reproduce"):
        check(records)
    records["runs"].pop("noise-wale-fixed")
    with pytest.raises(ValueError, match="eight"):
        check(records)
