import numpy as np
import pytest

from tools.trapped_resolution import difference, maxima, refined, validate


def test_clock_refinement_and_unchanged_acoustic_regions():
    case = dict(
        lattice_speed=0.003,
        ramp_steps=8000,
        steps=40000,
        snapshots=81,
        pockets=[dict(name="a", lattice=dict(padding=4)), dict(name="b", cell_ids=[17, 18])],
    )
    coarse = dict(
        common=dict(design_sha256="test", lattice_dt_s=2e-6),
        settings=case,
        trapped={"b": {}},
        filled_source_sha256={"test": "a"},
    )
    config = refined(case)
    assert config["pockets"][0]["lattice"]["padding"] == 5
    assert config["pockets"][1] == case["pockets"][1]
    assert config["ramp_steps"] == 2 * case["ramp_steps"]
    assert case["pockets"][0]["lattice"]["padding"] == 4
    fine = dict(coarse, common=dict(coarse["common"], lattice_dt_s=1e-6), settings=config)
    assert validate(coarse, fine) == 8000
    with pytest.raises(ValueError, match="interval"):
        validate(coarse, dict(fine, settings=refined(case, steps=121)))
    for bad in [
        dict(common=coarse["common"]),
        dict(settings=dict(config, ramp_steps=8000)),
        dict(filled_source_sha256={"a": "b"}),
        dict(trapped={"c": {}}),
    ]:
        with pytest.raises(ValueError, match="mismatched"):
            validate(coarse, dict(fine, **bad))


def test_synchronous_error_keeps_all_step_maxima():
    names = (
        "time_s",
        "cell_stress_Pa",
        "stress_cell_id",
        "lift_N",
        "tip_z_m",
        "min_separation_ratio",
        "ratio",
        "gas104_mean_Pa",
        "gas104_peak_Pa",
    )
    b = np.zeros(8, dtype=[(x, float) for x in names])
    b["time_s"] = 1e-6 * np.arange(1, 9)
    b["cell_stress_Pa"] = [2, 1, 2, 1, 6, 1, 2, 1]
    b["gas104_peak_Pa"][0] = 8
    a = b[1::2].copy()
    assert difference(a, b)["cell_stress_Pa"]["relative_l2"] == 0
    fine = maxima(b, ["gas104"])
    assert fine["peak_stress_Pa"] == 6
    assert fine["pressure"]["gas104"]["peak_local_Pa"] == 8
    with pytest.raises(ValueError, match="clock"):
        difference(b[::2], b)


def test_opposite_skin_peaks_are_not_simultaneous(tmp_path):
    from tools.trapped_resolution import competitors

    archive = tmp_path / "envelope.npz"
    raw = dict(
        cell_ids=np.array([0, 1, 2, 3]),
        critical_step=4,
        critical_cell_id=3,
        step_at_max=[4, 2, 4, 4],
        max_stress_Pa=[3.0, 8.0, 7.0, 9.0],
        critical_peak_von_mises=[3.0, 5.0, 7.0, 9.0],
    )
    np.savez(archive, **raw)
    record = dict(step=4, peak_stress_Pa=9, stress_cell_id=3)
    q = competitors(tmp_path, record, [1, 2, 2], 4)
    assert q["at_critical_step"][0]["index"] == [0, 1, 1]
    assert q["at_critical_step"][1]["id"] == 2
    assert q["by_own_maximum"][1]["id"] == 1
    assert q["by_own_maximum"][1]["simultaneous_Pa"] == 5.0
    for edit in [
        dict(cell_ids=[0, 2, 2, 3]),
        dict(critical_step=2),
        dict(critical_cell_id=1),
        dict(step_at_max=[1, 5, 3, 4]),
        dict(max_stress_Pa=[2, 8, 7, 9]),
    ]:
        np.savez(archive, **dict(raw, **edit))
        with pytest.raises(ValueError):
            competitors(tmp_path, record, [1, 2, 2], 4)


def test_display_trace_keeps_first_last_and_all_extrema():
    from tools.trapped_resolution import trace

    h = np.zeros(16000, dtype=[(k, float) for k in ("time_s", "tip_z_m", "cell_stress_Pa")])
    h["time_s"] = np.arange(len(h))
    h["tip_z_m"][114:116] = [-1, 1]
    h["cell_stress_Pa"][116] = 17
    a = trace(h)
    assert a["time_s"] == sorted(set(a["time_s"]))
    assert {0, 15999, 114, 115, 116} <= set(a["time_s"])
    assert max(a["cell_stress_Pa"]) == 17
