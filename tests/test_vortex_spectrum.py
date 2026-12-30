"""An independent, unreduced check on the frequency root finder and time march."""

import numpy as np
import pytest
from scipy import linalg

from terra.vortex import FiniteWing
from tools.vortex_spectrum import spectrum, transition


@pytest.mark.parametrize("m,n,L", [(3, 6, 4), (1, 5, 1)])
def test_full_map_predicts_step(m, n, L):
    wing = FiniteWing.goland(m, n, L, count=2)
    speed = 170.0
    A = transition(wing, speed)
    data = wing.release(speed, 0.20)
    steps = np.arange(len(data["time_s"]))
    gamma = wing.panels(data, steps, speed, 0.05)[0]
    state = [data[k] for k in ("q", "rate", "acceleration")]
    state += [gamma, gamma[np.maximum(steps - 1, 0)]]
    state += [gamma[np.maximum(steps - i, 0), -n:] for i in range(1, wing.grid.steps)]
    X = np.column_stack(state)
    np.testing.assert_allclose(X[1:], X[:-1] @ A.T, atol=1.0e-10, rtol=1.0e-9)


def test_full_spectrum_and_local_pole():
    wing = FiniteWing.goland(3, 6, 6, count=3)
    p = wing.neutral(175, 65)
    for sign in (-1, 1):
        u = p.speed_m_s + sign * 3
        pole = wing.pole(u, p.omega_rad_s)
        result = spectrum(wing, u)
        assert result["unstable_multipliers"] == (2 if sign > 0 else 0)
        leading = result["leading"][0]
        assert leading["growth_per_s"] == pytest.approx(pole.growth_per_s, abs=1e-8)
        assert leading["omega_rad_s"] == pytest.approx(pole.omega_rad_s, abs=1e-8)
    mu = linalg.eigvals(transition(wing, p.speed_m_s))
    assert abs(mu).max() == pytest.approx(1, abs=1e-10)
    assert np.count_nonzero(abs(abs(mu) - 1) < 1e-8) == 2


def test_invalid_speed():
    wing = FiniteWing.goland(3, 6, 6, count=2)
    with pytest.raises(ValueError, match="speed"):
        transition(wing, -1.0)


def test_equilibrated_mobile_cut_reference():
    import warnings
    from pathlib import Path

    from terra.cli import read_case
    from terra.study import dry_model

    cfg = read_case(Path(__file__).parents[1] / "cases" / "wing-springs-cut.json")
    with warnings.catch_warnings():
        warnings.simplefilter("error", linalg.LinAlgWarning)
        c, modes, _, _, y, _, _ = dry_model(cfg)
        wing = FiniteWing.from_sections(modes, y, 4, 8, 15)
        p = wing.neutral(11.0, 65.0)
        q = spectrum(wing, p.speed_m_s)
    assert q["unstable_multipliers"] == 0
    assert abs(q["leading"][0]["growth_per_s"]) < 1.0e-7
    assert abs(q["leading"][0]["omega_rad_s"] - p.omega_rad_s) < 1.0e-7
