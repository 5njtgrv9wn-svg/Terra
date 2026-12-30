"""Independent reference data and checks on the reduced aerodynamic equations."""

import numpy as np
import pytest

from terra.flutter import bollay_brown, goland, theodorsen


def test_theodorsen_limits():
    assert theodorsen(0) == 1
    assert theodorsen(1.0e6) == pytest.approx(0.5, abs=2e-7)
    assert theodorsen(1).imag < 0


@pytest.mark.parametrize(
    "case, bracket, expected, omega",
    [(bollay_brown, (20.0, 49.0), 78.5 * 0.44704, 81.8), (goland, (90.0, 175.0), 137.4, 69.351)],
)
def test_flutter(case, bracket, expected, omega):
    m = case()
    jones, exact = m.neutral(*bracket)
    # Engineering regression margins for published rounded/classical inputs.
    assert exact.speed == pytest.approx(expected, rel=0.04)
    assert exact.omega == pytest.approx(omega, rel=0.04)
    assert exact.residual < 1e-8
    assert abs(jones.speed / exact.speed - 1) < 0.04
    assert m.growth(0.95 * jones.speed).real < 0 < m.growth(1.05 * jones.speed).real
    assert (
        np.linalg.svd(m.dynamic_stiffness(exact.speed, exact.omega), compute_uv=False)[-1] < 1.0e-4
    )


def test_goland_refines():
    coarse = goland(2).neutral(90.0, 175.0)[1]
    medium = goland(4).neutral(90.0, 175.0)[1]
    fine = goland(6).neutral(90.0, 175.0)[1]
    assert abs(fine.speed / medium.speed - 1) < 0.005
    assert abs(fine.speed - medium.speed) < abs(fine.speed - coarse.speed)
    assert goland().divergence_speed() == pytest.approx(252.31, rel=0.025)
