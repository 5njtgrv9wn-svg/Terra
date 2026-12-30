"""Independent comparison of fitted records for a physical cut."""

import numpy as np
import pytest

from tools.vibration_study import fit


def test_force_audit_phase_and_superposition_on_incomplete_period():
    t = np.arange(1, 153) / 1400
    z = np.arange(15).reshape(5, 3) * (1 + 2.4j)
    rng = np.random.default_rng(1948)
    f = 37.5
    y = np.imag(np.exp(2j * np.pi * t[:, None, None] * f) * z)
    y += rng.standard_normal(z.shape) + t[:, None, None] * 0.03
    result, err = fit(t, y, f)
    np.testing.assert_allclose(result, z, atol=2e-13)
    assert np.max(abs(err)) < 2e-13
    np.testing.assert_allclose(fit(t, y.sum(axis=1), f)[0], z.sum(axis=0))
    for times in (t[::-1], t[:9], t[::25]):
        with pytest.raises(ValueError, match="resolved cycle"):
            fit(times, y[: len(times)], f)
