import numpy as np
import pytest

from tools.beam_orbit import setup
from tools.orbit_registration import reflection, registration


def test_mirror_uses_half_turn_within_each_period():
    phase = np.linspace(0, 4 * np.pi, 16, endpoint=False)
    ramp = np.repeat([2, 3], 8)
    lift = ramp * np.cos(phase) + 0.02
    drag = ramp * np.sin(2 * phase) + 0.1
    q = {f"Q{i}_Nm": (1 + i) * lift for i in range(8)}
    h = dict(CL=lift, CD=drag, **q)
    other = {
        k: (1 if k == "CD" else -1) * np.roll(x.reshape(2, 8), 4, axis=1).ravel()
        for k, x in h.items()
    }
    for value in reflection(h, other, 8).values():
        assert value["rms_difference"] == 0
    tests = reflection(h, h, 8)
    assert tests["CL"]["mean_difference"] == pytest.approx(0.04)
    assert tests["CD"]["rms_difference"] < 1e-13
    other["Q4_Nm"] += 0.2
    assert reflection(h, other, 8)["Q4_Nm"]["rms_difference"] == pytest.approx(0.2)
    for n in (-2, 0, 5, 12):
        with pytest.raises(ValueError, match="cycles|even"):
            reflection(h, other, n)


def test_only_registration_may_change_within_a_wall():
    ref = {"speed_m_s": 27.0, "frequency_Hz": 7.0}
    for wall in ("sharp", "roma", "bao5"):
        s = setup(ref, wall, 16, 0.05, offset=-0.25)
        assert registration(s, ref) == (16, wall, -0.25)
        s["beam"]["lattice_speed"] *= 0.5
        with pytest.raises(ValueError, match="registration"):
            registration(s, ref)


@pytest.mark.parametrize("n", [2, 5, 16, 3316])
def test_reflection_distinguishes_periodic_and_variable_error(n):
    from tools.orbit_registration import split_mismatch

    phase = np.arange(n) * 2 * np.pi / n
    # Variation changes across cycles and at a given phase.
    wave = -4 + 0.6 * np.cos(phase) - 0.8 * np.sin(phase)
    vary = np.array([-2, 0, 2])[:, None] * np.cos(phase)
    if n > 2:
        wave += 3 * np.sin(2 * phase)
    r = split_mismatch(wave + vary)
    assert r["mean"] == pytest.approx(4)
    assert r["fundamental"] == pytest.approx(0.6 if n == 2 else 1 / np.sqrt(2))
    assert r["higher"] == pytest.approx(0 if n == 2 else 3 / np.sqrt(2))
    assert r["variable"] == pytest.approx(np.sqrt(np.mean(vary**2)))


def test_invalid_mismatch():
    from tools.orbit_registration import split_mismatch

    for data in ([], [[1]], [[np.inf, 2]], [[], []]):
        with pytest.raises(ValueError):
            split_mismatch(np.array(data))
