"""Independent AGREE trace checks with no solver or experimental data."""

from types import SimpleNamespace

import numpy as np
import pytest

from tools import agree_data as ag
from tools import agree_hrr_plot as plot
from tools import agree_hrr_report as audit
from tools import agree_orbit as driver
from tools import agree_prefix as prefix


@pytest.mark.parametrize("n,k", [(99, 46), (100, 50), (100, 40), (200, 20)])
def test_alternating_load_and_one_sided_energy(n, k):
    t = np.arange(n)
    signal = np.cos(2 * np.pi * k * t / n)
    a = audit.force_window(7 + signal)
    rms = 1 if 2 * k == n else 2**-0.5
    assert a["mean"] == pytest.approx(7)
    assert a["rms_about_mean"] == pytest.approx(rms)
    assert a["rms_above_04_cycles_per_step"] == pytest.approx(rms if k / n >= 0.4 else 0)
    # The second difference has the predicted sin^2 transfer even
    # without a periodic closing stencil on the first and last samples.
    expected = np.sin(np.pi * k / n) ** 2 * np.mean(signal[1:-1] ** 2) ** 0.5
    assert a["rms_d2_over_4"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        audit.force_window(np.ones(2))


def test_block_differences_do_not_cross_boundaries():
    stepped = np.repeat([1, 3, 5], [100, 100, 17])
    times, alternating = plot.blocks(stepped, second=True)
    assert list(times) == [100, 200]
    assert list(alternating) == [0, 0]
    assert list(plot.blocks(stepped)[1]) == [1, 3]


def arrays(n):
    h = {k: np.zeros(n) for k in driver.HISTORY}
    times = np.unique(np.r_[np.arange(100, n, 100), n])
    s = {k: np.zeros(len(times)) for k in prefix.SAMPLES}
    s["step"] = times.astype(float)
    return h, s


def test_equal_time_window_ignores_irregular_failure_endpoint_and_prior_samples():
    h, s = arrays(1201)
    s["max_lattice_Mach"][:] = 0.17
    s["max_lattice_Mach"][[0, 1, -1]] = 0.31
    h["CL"][:201] = -0.003
    out = audit.window(h, s, 202, 1201)
    assert out["samples"] == 10
    assert out["peak_sampled_lattice_Mach"] == pytest.approx(0.17)
    assert out["loads"]["CL"]["mean"] == 0
    with pytest.raises(ValueError):
        audit.window(h, s, 0, 1200)
    with pytest.raises(ValueError):
        audit.window(h, s, 1, 99)


def test_rejected_or_unphysical_trace_cannot_pass_as_a_scored_case(monkeypatch):
    c = driver.Case("orbit", 40, "tunnel")
    h, s = arrays(c.steps)
    h["links"][:] = 10
    h["mirror_dCM"][:] = 0.0101
    monkeypatch.setattr(prefix, "failure_record", lambda *args: {"rejected_pull": None})
    out = audit.conclusion(c, None, None, {"completed": False}, h, s)
    assert out["status"] == "stopped" and out["work"] is None
    out = audit.conclusion(c, None, None, {"completed": True}, h, s)
    assert out["status"] == "tunnel_failed" and out["work"] is None
    h["mirror_dCM"][:] = 0
    # Original wall gate uses every 400th step and the last, not
    # the additional every-100-step diagnostic.
    s["wall_normal_rms_over_U"][s["step"] % 400 != 0] = 0.2
    s["wall_normal_rms_over_U"][-1] = 0
    expected = {"mean_closed_J": -1.2}
    monkeypatch.setattr(audit.report, "orbit", lambda *args: (expected, None))
    out = audit.conclusion(c, None, None, {"completed": True}, h, s)
    assert out["status"] == "scored" and out["work"] == expected
    s["wall_normal_rms_over_U"][-1] = 0.2
    assert audit.conclusion(c, None, None, {"completed": True}, h, s)["work"] is None


def test_committed_load_identities_and_beta_bounds():
    c = driver.Case("orbit", 40, "tunnel")
    h, s = arrays(100)
    h["rate_rad_s"][:] = 2
    h["CL"][:] = 1
    h["CM_ea"][:] = ag.EA[0] - 0.25
    h["work_J"][:] = h["CM_ea"] * 2 * c.dt * ag.TORQUE
    audit.validate(c, h, s, False)
    h["CM_quarter"][0] = 0.01
    with pytest.raises(ValueError, match="torque"):
        audit.validate(c, h, s, False)
    h["CM_quarter"][0] = 0
    s["beta_max"][0] = 0.1
    with pytest.raises(ValueError, match="activation"):
        audit.validate(c, h, s, False)
    s["beta_mean"][0] = 0.02
    audit.validate(c, h, s, True)
    s["beta_over_01"][0] = 0.3
    with pytest.raises(ValueError, match="activation"):
        audit.validate(c, h, s, True)


def test_mirror_and_body_rotation_for_failed_site():
    c = driver.Case("orbit", 40, "tunnel")
    ref = SimpleNamespace(vertices=np.array([[0, 0], [1, 0], [1, 0.1], [0, 0.1]]))
    a = np.deg2rad(-17)
    x, z = driver.rotate((np.array([0.65, 0.15]) - ag.EA) * ag.CHORD, a)
    for mirrored, zz in [(False, z), (True, ag.WIDTH - z)]:
        out = audit.position(c, ref, [x, 0, zz], a)
        assert out["reflected"] == mirrored
        assert out["x_c"] == pytest.approx(0.65)
        assert out["z_c"] == pytest.approx(0.15)
        assert out["foil_distance_cells"] == pytest.approx(2)


def test_matching_build_histories_distinguish_signed_zero_and_different_rejection():
    ha, sa = arrays(1020)
    hb, sb = arrays(1080)
    old = ({"accepted": 1020, "first_rejected_step": 1021}, ha, sa)
    new = ({"accepted": 1080, "first_rejected_step": 1081}, hb, sb)
    out = audit.build_comparison(old, new)
    assert out["loads_identical_bits"] and out["samples_identical_bits"]
    assert out["common_samples"] == 10
    hb["CM_ea"][0] = -0.0
    sb["max_lattice_Mach"][0] += 0.001
    out = audit.build_comparison(old, new)
    assert not out["loads_identical_bits"] and not out["samples_identical_bits"]
    assert out["max_abs_load_delta"]["CM_ea"] == 0
