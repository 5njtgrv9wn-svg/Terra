"""Controls for temporal load noise and the six exterior settings."""

import json

import numpy as np
import pytest

from terra.study import _case
from tools.exterior_study import check_settings, generate, matrix, read_record
from tools.load_spectrum import late_signals, spectrum
from tools.wing_noise import inputs


def test_six_models_and_equal_weight_grids(tmp_path):
    rows = list(matrix([16, 24], [6, 9], members=[2, 4]))
    assert len(rows) == 40
    root = tmp_path / "inputs"
    generate(root, rows)
    assert len(list(root.glob("*.json"))) == 80
    for name, cfg, count in rows:
        assert json.loads((root / (name + ".json")).read_text()) == cfg
        c = _case(cfg)
        assert c.steps * c.dt == pytest.approx(1.0)
        assert c.ramp_steps * c.dt == pytest.approx(0.04)
        assert (c.sgs == "wale") == name.endswith("-wale")
        assert c.displaced_mass == ("sharp" not in name)
        assert (c.marker_kernel == "bao5") == ("bao5" in name)
        if count:
            assert count in (2, 4) and not c.checkpoint_every


def test_matching_clocks_and_perturbations():
    controls = dict(inputs())
    base = _case(controls["noise-wale-fixed"])
    for name, cfg in controls.items():
        c = _case(cfg)
        assert c.flow_options["shape"] == base.flow_options["shape"]
        assert c.dt == base.dt / (2 if "slow" in name else 1)
        assert c.dt * c.steps == base.dt * base.steps
        assert c.dt * c.ramp_steps == base.dt * base.ramp_steps
        assert c.gust_amplitude_m_s == (0 if "quiet" in name else 0.018)
        assert ("fixed" in name) == (cfg["kind"] == "rigid-wing")


@pytest.mark.parametrize("n", [100, 101])
def test_periodogram_normalization_including_nyquist(n):
    j = np.arange(n)
    fast = n // 2
    a = 7 + np.cos(2 * np.pi * 3 * j / n) + 3 * np.cos(2 * np.pi * fast * j / n)
    r = spectrum(a, 1.0 / n)
    v = 9.0 if n % 2 == 0 else 4.5
    assert r["mean"] == pytest.approx(7.0)
    assert r["rms"] ** 2 == pytest.approx(v + 0.5)
    assert r["rms_above_80pct_Nyquist"] ** 2 == pytest.approx(v)
    assert r["variance_share_above_80pct_Nyquist"] == pytest.approx(v / (v + 0.5))
    assert r["dominant_Hz"] == pytest.approx(fast)
    assert abs(r["hann_peak_Hz"] - fast) <= 1.01
    assert r["lag_one"] < -0.7


def test_late_window_and_quiet_channel():
    t = np.arange(100) / 100
    d = late_signals({"time_s": t, "CL": 3 * (t < 0.30), "CD": (-1.0) ** np.arange(100)}, 0.01)
    assert d["CL"]["dominant_Hz"] is None
    assert d["CL"]["variance_share_above_80pct_Nyquist"] is None
    assert d["CD"]["lag_one"] == -1.0
    assert d["CD"]["dominant_Hz"] == pytest.approx(50.0)
    with pytest.raises(ValueError):
        spectrum([1, np.nan] * 50, 0.01)


def test_mismatched_solver_and_failed_run_never_supply_a_fit(tmp_path):
    _, cfg, _ = next(matrix([16], [6], ["sharp-wale"]))
    c = _case(cfg)
    with pytest.raises(ValueError, match="fluid models"):
        check_settings({"astra": dict(c.flow_options, cw=0.3)}, c, 0)
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    state = dict(status="failed", error="iteration limit", exception="ConvergenceError", samples=12)
    (tmp_path / "status.json").write_text(json.dumps(state))
    out = read_record(tmp_path, cfg, 0, {})
    assert out["status"] == "failed" and "fit" not in out and out["accepted"] == 12
    with pytest.raises(ValueError, match="physical|settings"):
        read_record(tmp_path, dict(cfg, cw=0.4), 0, {})


def test_unrelated_runtime_error_must_not_be_reported_as_a_flow_guard(tmp_path):
    _, cfg, _ = next(matrix([16], [6], ["bao5-wale"]))
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    state = dict(status="failed", error="missing solver", exception="RuntimeError", samples=10)
    (tmp_path / "status.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="fluid failure"):
        read_record(tmp_path, cfg, 0, {})


def test_release_comparison_keeps_failures_and_checks_bands():
    from tools.exterior_plot import table

    data = {"runs": {}}
    for k, c, _ in matrix([16], [6]):
        data["runs"][k] = dict(
            status="complete",
            settings=c,
            spectra=dict(
                CD=dict(
                    mean=0.2,
                    rms=0.02,
                    rms_above_80pct_Nyquist=0.01,
                    variance_share_above_80pct_Nyquist=0.25,
                )
            ),
            mean_CD=0.2,
            budget=dict(energy_rate_per_s=0.1),
            fit=dict(direction="uncertain", windows=dict(full=dict(pitch=None))),
        )
    row = data["runs"].pop("wallmix-6-16-bao5-wale")
    with pytest.raises(ValueError, match="full set"):
        table(data)
    data["runs"]["wallmix-6-16-bao5-wale"] = dict(
        status="failed", settings=row["settings"], accepted=1044, reason="fluid guard"
    )
    result = table(data)
    assert "fluid guard at 1,044 steps" in result and result.count("25.000%") == 5
    r = data["runs"]["wallmix-6-16-roma"]
    r["spectra"]["CD"]["rms_above_80pct_Nyquist"] = 0.023
    with pytest.raises(ValueError, match="high band"):
        table(data)
    r["spectra"]["CD"]["rms_above_80pct_Nyquist"] = 0.015
    with pytest.raises(ValueError, match="variance share"):
        table(data)
    r["settings"]["speed_m_s"] = 9
    with pytest.raises(ValueError, match="settings"):
        table(data)


def test_limit_multiple_grid_controls_to_declared_speeds_and_levels():
    rows = list(matrix([16, 24], [6, 9], members=[2, 4], phase_at=[[16, 6]]))
    assert sum(not count for _, _, count in rows) == 24
    assert {label for label, _, count in rows if count} == {
        f"phase-flex-6-16-{wall}-{count}" for count in (2, 4) for wall in ("sharp", "roma")
    }
    for options in (
        dict(phase_at=[[16, 6]]),
        dict(members=[2], phase_at=[[16, 12]]),
        dict(members=[2], phase_at=[[16, 6]], models=["bao5"]),
    ):
        with pytest.raises(ValueError, match="phase controls"):
            list(matrix([16], [6, 9], **options))
