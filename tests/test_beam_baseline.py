import numpy as np
import pytest

from tools.beam_baseline import common_path, compare, difference, measures
from tools.beam_study import case


def trajectory(scale):
    t = np.linspace(0, 1.5, 1501)
    a = np.tile([1.0, 2.0], (len(t), 1)) * scale
    q, v = 0.5 * t[:, None] ** 2 * a, t[:, None] * a
    K = np.diag([1.0, 5.0])
    M = np.diag([7.0, 9.0])
    md = np.eye(2)
    Q = a @ (M - md).T + q @ K.T
    return dict(t=t, q=q, qv=v, qa=a, Q=Q, dry_M=M, M_displaced=md, K=K, C=np.zeros_like(M))


def signal(data, gust):
    x = data["q"][1:, 0]
    return dict(
        time_s=data["t"][1:],
        gust_m_s=gust * (data["t"][1:] < 0.1),
        tip_z_m=x,
        tip_axis_z_m=x,
        twist_deg=2 * x,
        CL=x,
        CM=x,
        clamp_flexure_Nm=x,
        clamp_torsion_Nm=x,
    )


def test_difference_keeps_structural_work_cross_terms():
    a, b = trajectory(1.0), trajectory(0.25)
    result = compare(a, b, signal(a, 1e-4), signal(b, 0), impulse=False)
    assert result["post_pulse"]["CM"]["unforced_over_forced"] == pytest.approx(0.25)
    assert result["post_pulse"]["twist_deg"]["difference_peak"] == pytest.approx(
        0.75 * 2 * 0.5 * 1.5**2
    )
    r = result["difference_work"]["exterior_estimate"]
    assert r["relative_balance_error"] < 1e-12
    assert r["total_J"] == pytest.approx(r["energy_change_J"])
    b["Q"][500, 1] += 5
    with pytest.raises(ValueError, match="incremental"):
        compare(a, b, signal(a, 1e-4), signal(b, 0), impulse=False)


def test_control_requires_matching_case_clock_operator_and_no_gust():
    x = case("sharp", control="zero")
    assert common_path(case("sharp", control="small"), x)
    assert not common_path(case("roma"), x)
    assert not common_path(case("sharp"), dict(x, speed_m_s=3))
    a, b = trajectory(1), trajectory(0.25)
    with pytest.raises(ValueError, match="gust"):
        compare(a, b, signal(a, 1.0), signal(b, 0.1), impulse=False)
    with pytest.raises(ValueError, match="clock"):
        difference(a, dict(b, t=b["t"] + 1e-10))
    with pytest.raises(ValueError, match="structural"):
        difference(a, dict(b, K=2 * b["K"]))
    with pytest.raises(ValueError, match="aligned"):
        difference(a, dict(b, Q=b["Q"][:-1]))
    assert measures(np.zeros(2), np.ones(2))["unforced_over_forced"] is None
