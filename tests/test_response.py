import numpy as np
import pytest

from terra.response import dominant, envelope, harmonic


def test_harmonic_amplitude_and_growth():
    t = np.arange(2048) / 300
    freq = 4.2
    signal = 0.032 * np.sin(2 * np.pi * freq * t + 0.25)
    trend = 1.0 + 0.5 * t
    h = harmonic(t, signal + trend, freq)
    assert h["amplitude"] == pytest.approx(0.032)
    assert h["phase_deg"] == pytest.approx(np.degrees(0.25))
    assert h["drift_per_s"] == pytest.approx(0.5)
    for rate in [-0.3, 0.28]:
        y = signal * np.exp(rate * t) + trend
        fit = envelope(t, y)
        assert fit["growth_per_s"] == pytest.approx(rate, abs=1e-7)
        assert fit["frequency_Hz"] == pytest.approx(freq)
        assert fit["relative_fit_error"] < 1e-7
    assert envelope(t, np.ones_like(t)) is None


def test_no_spectrum_with_missing_samples():
    with pytest.raises(ValueError, match="uniform"):
        dominant([1, 2, 4, 5, 6, 7, 8, 9], [2] * 8)


def test_multiple_modes_keep_distinct_growth_rates():
    from terra.response import pencil

    t = np.arange(4096) / 2048.0
    a = np.exp(0.28 * t) * np.sin(2 * np.pi * 6.2 * t)
    b = np.exp(-0.41 * t) * np.sin(2 * np.pi * 8.3 * t + 0.17)
    fits = pencil(
        t,
        {
            "pitch": a + 2 * b + 0.04 * t,
            "plunge": (a - b - 0.78 * t) * 0.002,
            "zero": np.zeros_like(a),
        },
    )
    resolved = fits["fits"][-1]
    assert resolved["rank"] == 6
    assert len(resolved["oscillatory"]) == 2
    assert max(resolved["relative_fit_error"].values()) < 1.0e-9
    for mode, rate, f in zip(resolved["oscillatory"], [0.28, -0.41], [6.2, 8.3]):
        assert mode["growth_per_s"] == pytest.approx(rate, abs=1.0e-8)
        assert mode["frequency_Hz"] == pytest.approx(f, abs=1.0e-8)
    assert pencil(t, {"zero": np.ones_like(t)}) is None
