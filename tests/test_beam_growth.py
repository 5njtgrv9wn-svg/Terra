import numpy as np
import pytest

from tools.beam_growth import LOAD_CHANNELS, STARTS, brackets, compare, decision, table
from tools.beam_study import case


def _windows(g):
    rows = []
    for start in STARTS:
        fit = dict(
            frequency_Hz=11.0,
            growth_per_s=g,
            relative_fit_error=0.013,
            at_bound=False,
            cycles=6,
            descriptive=True,
        )
        mode = dict(fit, relative_norm=dict.fromkeys(LOAD_CHANNELS, 0.85))
        poles = dict(
            rank=4, oscillatory=[mode], relative_fit_error=dict.fromkeys(LOAD_CHANNELS, 0.035)
        )
        work = dict(
            total_J=1e-9 * g,
            energy_change_J=1e-9 * g,
            work_over_twice_integrated_energy_per_s=g,
            relative_balance_error=1e-14,
        )
        rows.append(
            dict(
                start_s=start,
                end_s=1.5,
                fits=dict(twist_deg=fit, tip_z_m=fit.copy()),
                twist_crests=dict(fit, log_error=0.02, pairs=6),
                modes=dict(fits=[poles]),
                work=dict(dt_s=0.00001, exterior_estimate=work),
            )
        )
    return rows


@pytest.mark.parametrize("g", [-0.07, 0.3])
def test_consistent_directions(g):
    d = decision(_windows(g), 0.001)
    assert d["direction"] == d["twist"]["direction"] == ("growth" if g > 0 else "decay")
    assert d["checks"][1]["joint"][0]["rank"] == 4
    assert decision(_windows(g), 0.051)["direction"] == "uncertain"


@pytest.mark.parametrize(
    "kind", ["tip", "crests", "work", "energy", "moments", "sign", "phase", "timing"]
)
def test_every_window_and_channel_matters(kind):
    rows = _windows(0.2)
    w = rows[1]
    if kind == "timing":
        w["start_s"] += 0.02
        with pytest.raises(ValueError, match="start"):
            decision(rows, 0.001)
        return
    if kind == "tip":
        w["fits"]["tip_z_m"]["descriptive"] = False
    if kind == "sign":
        w["fits"]["tip_z_m"]["growth_per_s"] = -0.01
    if kind == "crests":
        w["twist_crests"]["pairs"] = 2
    if kind == "work":
        w["work"]["exterior_estimate"]["work_over_twice_integrated_energy_per_s"] = -0.2
    if kind == "energy":
        w["work"]["exterior_estimate"]["relative_balance_error"] = 0.01
    if kind == "phase":
        w["fits"]["tip_z_m"]["frequency_Hz"] = 15
    if kind == "moments":
        w["modes"]["fits"][0]["relative_fit_error"]["clamp_torsion_Nm"] = 0.3
    assert decision(rows, 0.001)["direction"] == "uncertain"


def test_never_skip_an_ambiguous_station_or_join_two_resolutions():
    def record(speed, level, g):
        return dict(
            case=case("sharp", speed, level, "small"),
            status="complete",
            diagnostics=dict(rotation_check=dict(peak_rad=0.01)),
            summary=dict(max_rotation_rad=0.01),
            windows=_windows(g),
        )

    runs = {"hi": record(100, 16, 0.5), "lo": record(90, 16, -0.4), "other": record(97, 24, 0.2)}
    study = dict(starts_s=STARTS, runs=runs)
    data = compare(study)
    assert data["adjacent_changes"][0]["first"] == "lo"
    assert "+0.500" in table(data)
    runs["failed"] = dict(status="failed", case=case("sharp", 94, 16, "small"))
    assert compare(study)["adjacent_changes"] == []
    runs["failed"] = record(94, 16, 0)
    assert compare(study)["adjacent_changes"] == []
    with pytest.raises(ValueError, match="repeated"):
        brackets(dict(data["runs"], again=data["runs"]["lo"]))
    runs["failed"]["case"]["offset_dx"] = 0.25
    with pytest.raises(ValueError, match="centred"):
        compare(study)
    with pytest.raises(ValueError, match="nonfinite"):
        decision(_windows(0.2), np.inf)
