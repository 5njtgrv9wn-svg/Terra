"""Frequency, phase, wake projection and work of an unforced inlet case."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tools.steady_inlet import energy, peak, project, wake_projection


def test_phase_and_physical_period_ledger():
    t = np.arange(1, 5001) * 0.0001
    f = 43.37
    lift = 0.5 + 0.3 * t + np.sin(2 * np.pi * f * t)
    response = 0.01 + 0.001 * t + 0.0004 * np.sin(2 * np.pi * f * t - 0.24)
    spec = peak(t, lift)
    assert spec["bin_Hz"] == pytest.approx(44)
    assert spec["fit"]["frequency_Hz"] == pytest.approx(f, abs=1e-6)
    r = project(t, response, f)
    assert r["phase_deg"] == pytest.approx(np.rad2deg(-0.24))
    assert r["amplitude"] == pytest.approx(0.0004)
    assert r["variance_explained"] == pytest.approx(1)
    assert peak(t, np.ones_like(t))["fit"] is None
    assert peak(t, np.cos(2 * np.pi * 3 * t))["fit"] is None

    loss = np.full_like(t, 1.5e-9)
    delta = np.full_like(t, 2e-9)
    record = dict(
        time_s=t, kinetic_J=np.cumsum(delta), elastic_J=0 * t, work_J=loss + delta, damping_J=loss
    )
    b = energy(record, f)
    assert b["cycles"] == 21
    assert_allclose(b["work_J"], 3.5e-9 / (0.0001 * f), rtol=1e-11)
    assert b["scaled_defect"] < 1e-11
    assert b["mean_power_W"] == pytest.approx(3.5e-5)


def test_projection_separates_temporal_and_spanwise_content(tmp_path):
    cfg = dict(
        steps=2000,
        lattice_speed=0.01,
        chord_m=1.0,
        speed_m_s=1.0,
        cells_per_chord=10,
        wake_interval=5,
    )
    step = np.arange(5, 2001, 5)
    t = step * 0.001
    field = np.zeros((len(step), 1, 4, 2, 5))
    # The sensed component oscillates with the same phase but has
    # three times the amplitude at every other span station.
    field[:, 0, :, :, 2] = (
        np.sin(2 * np.pi * 20 * t)[:, None, None] * np.array([1.0, 3.0, 1.0, 3.0])[None, :, None]
    )
    np.savez(
        tmp_path / "wake.npz", step=step, samples=field, x_m=[2.0], y_m=np.arange(4), z_m=[-1, 1]
    )
    item = wake_projection(tmp_path, cfg, 20)[0]
    assert item["rms_amplitude_over_U"] == pytest.approx(np.sqrt(5))
    assert item["span_varying_fraction"] == pytest.approx(0.2)
    assert item["variance_explained"] == pytest.approx(1)
    with pytest.raises(ValueError, match="undersampled"):
        wake_projection(tmp_path, cfg, 120)


def test_controls_keep_inlet_quiescent_after_ramp():
    from tools.wing_matrix import matrix

    grids = matrix([16], [], 5, wall="sharp", boundary="radiation", collision="recursive")
    for suffix in ["", "-rigid"]:
        label = "sharp-rec-rad-separated-wake" + suffix
        b = grids[label + "-16"]
        assert b["alpha_deg"] == 14 and b["steps"] == 16000
        assert b["gust_amplitude_m_s"] == 0 and b["gust_frequency_Hz"] == 0
        for control in ["-half-dt", "-large", "-skin"]:
            c = grids[label + control + "-16"]
            for key in ["wake_interval", "steps", "ramp_steps"]:
                assert c[key] * c["lattice_speed"] == pytest.approx(b[key] * b["lattice_speed"])
            assert c["kind"] == b["kind"]
            assert c["alpha_deg"] == b["alpha_deg"]


def test_ambiguous_or_altered_failure_rejected(tmp_path):
    import json

    from tools.steady_inlet import collect

    name = "rec-rad-separated-wake-16"
    for suffix in ["", "-one"]:
        p = tmp_path / (name + suffix)
        p.mkdir()
        (p / "status.json").write_text(json.dumps(dict(status="failed")))
        (p / "case.json").write_text("{}")
        with pytest.raises(ValueError, match="multiple records" if suffix else "differs"):
            collect(tmp_path, [16])


def test_cross_build_prefix_requires_every_original_row(tmp_path):
    import pytest

    from tools.refill_check import prefix
    from tools.steady_inlet import collect

    a, b = [tmp_path / k for k in ("old", "new")]
    a.mkdir()
    b.mkdir()
    x = "step,work_J\n1,0.01\n2,0.002\n"
    (a / "history.csv").write_text(x)
    (b / "history.csv").write_text(x + "3,-.005\n")
    assert prefix(a, b, 2)["identical_steps"] == 2
    for n in [1, 3]:
        with pytest.raises(ValueError):
            prefix(a, b, n)
    (b / "history.csv").write_text(x.replace(".002", ".003"))
    with pytest.raises(ValueError, match="step 2"):
        prefix(a, b, 2)
    with pytest.raises(ValueError, match="retries"):
        collect(tmp_path, [16], refill=True)


def test_fixed_response_is_projected_at_moving_frequency(tmp_path):
    from terra.output import sha256
    from tools.steady_inlet import fixed_frequency_comparison, project

    t = np.arange(1, 2001) / 1000
    y = np.cos(2 * np.pi * 18 * t)
    cases = []
    for name, kind in [("free", "wing"), ("fixed", "rigid-wing")]:
        folder = tmp_path / name
        folder.mkdir()
        cl = y if name == "free" else 0.1 * y + np.cos(2 * np.pi * 21 * t)
        path = folder / "history.csv"
        np.savetxt(
            path, np.c_[t, cl, 2 * cl], header="time_s,CL,wake_z_m_s", comments="", delimiter=","
        )
        cases.append(
            dict(
                run=name,
                case=dict(steps=len(t), kind=kind),
                source_sha256={"a": "b"},
                sha256={"history.csv": sha256(path)},
                common={
                    "CL": project(t[1000:], cl[1000:], 18),
                    "wake_z_m_s": project(t[1000:], 2 * cl[1000:], 18),
                },
            )
        )
    moving, fixed = cases
    result = fixed_frequency_comparison(tmp_path, moving, fixed)
    assert result["fixed_over_moving"]["CL"] == pytest.approx(0.1, abs=0.001)
    assert result["fixed"]["CL"]["full"]["variance_explained"] < 0.02
    assert len(result["fixed"]["CL"]["halves"]) == 2
    fixed["case"]["steps"] += 1
    with pytest.raises(ValueError, match="mismatched"):
        fixed_frequency_comparison(tmp_path, moving, fixed)
    fixed["case"]["steps"] -= 1
    (tmp_path / "fixed/history.csv").write_text("bad")
    with pytest.raises(ValueError, match="history changed"):
        fixed_frequency_comparison(tmp_path, moving, fixed)
