"""Conservation of sampled fluctuation energy across the spectral report."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.cli import execute
from terra.study import estimate
from terra.wake import analyze_wake, line_statistics


@pytest.mark.parametrize(("ny", "mode"), [(16, 0), (16, 8), (17, 8), (15, 2), (16, 4)])
def test_spanwise_spectrum_and_mean_projection(ny, mode):
    t = np.arange(320) / 160
    y = np.arange(ny)
    a = np.zeros((len(t), ny, 2, 5))
    a[..., 0] = 2.5
    a[..., 1] = t[:, None, None] * 0.35
    a[..., 2] = 0.22 * np.cos(2 * np.pi * 4 * t[:, None, None])
    a[..., 0] += (
        0.8
        * np.sin(2 * np.pi * 9 * t[:, None, None])
        * np.cos(2 * np.pi * mode * y[None, :, None] / ny)
    )
    a[..., 3:] = [1, 1e-4]
    result = line_statistics(t, a, {"rho_kg_m3": 1, "speed_m_s": 2.5, "nu_m2_s": 1e-5}, 4)
    e = np.array(result["residual_by_spanwise_mode_over_U2"])
    assert np.argmax(e) == mode
    assert result["residual_energy_over_U2"] == pytest.approx(e[mode])
    assert result["span_varying_fraction"] == pytest.approx(float(mode != 0))
    assert result["short_wave_fraction"] == pytest.approx(float(mode * 4 >= ny))
    assert result["sgs_to_molecular"]["mean"] == pytest.approx(10)
    assert result["fluctuation_energy_over_U2"] == pytest.approx(
        0.5 * sum(np.mean(np.var(a[..., k] / 2.5, axis=0)) for k in range(3))
    )
    assert abs(result["decomposition_error"]) < 1e-14
    assert result["fundamental_after_drift_over_U2"] > 0
    assert result["drift_energy_over_U2"] > 0


def _case():
    cfg = json.loads((Path(__file__).parents[1] / "cases" / "wing-small.json").read_text())
    return dict(
        cfg,
        wake_interval=4,
        steps=144,
        threads=1,
        snapshots=3,
        gust_amplitude_m_s=0,
        gust_frequency_Hz=0,
        ramp_steps=40,
    )


def test_estimate_and_bad_lines():
    cfg = _case()
    m = estimate(cfg)
    assert m["wake_payload_bytes"] == 36 * 21 * m["shape"][1] * 20
    assert m["wake_samples_per_transit"] == pytest.approx(40)
    with pytest.raises(ValueError, match="distinct wake"):
        estimate(dict(cfg, cells_per_chord=6))
    with pytest.raises(ValueError, match="interval"):
        estimate(dict(cfg, wake_interval=True))


@pytest.mark.astra
@pytest.mark.parametrize("fixed", [False, True])
def test_probes_are_passive_and_time_resolved(tmp_path, fixed):
    pytest.importorskip("astra_les")
    cfg = _case()
    if fixed:
        cfg["kind"] = "rigid-wing"
        for k in ("material", "zeta_first", "modes", "controls", "displaced_mass"):
            cfg.pop(k, None)
    path = tmp_path / "wing"
    score = execute(cfg, path)
    r = analyze_wake(path)
    assert r["samples"] == 18
    assert r["span_sites"] == estimate(cfg)["shape"][1]
    assert len(r["stations"]) == 3
    assert not r["ramp_in_window"]
    assert r["stations"][0]["fluctuation_energy_over_U2"] > 0
    assert "wake.npz" in [f.name for f in path.iterdir()]
    assert score == execute(dict(cfg, wake_interval=0), tmp_path / "without")
    with pytest.raises(ValueError, match="wake_interval"):
        analyze_wake(tmp_path / "without")
