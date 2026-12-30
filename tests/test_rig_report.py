"""A mechanical-energy test independent of identifying any pole."""

import numpy as np
import pytest

from tools.rig_controls import controls
from tools.rig_report import assessment, energy_rate
from tools.sodja import MEASURED


def test_rig_controls_keep_rig_and_physical_windows():
    for config, measured in MEASURED.items():
        stem = f"link-sodja{config}-s{measured['speed_m_s']:g}"
        cases = dict(controls(config, 32))
        base, half = cases[stem + "-32"], cases[stem + "-half-dt-32"]
        for key in ["steps", "ramp_steps", "checkpoint_every"]:
            assert half[key] * half["lattice_speed"] == base[key] * base["lattice_speed"]
        assert all(c["mount"] == base["mount"] and c["section_only"] for c in cases.values())
        assert base["gust_amplitude_m_s"] == 10 * cases[stem + "-tiny-32"]["gust_amplitude_m_s"]
        assert cases[stem + "-shift-32"]["offset_dx"] == 0.25


@pytest.mark.parametrize("rate", [-1.3, 0, 0.7])
def test_energy_rate_on_exponential_envelope(tmp_path, rate):
    k = np.arange(1, 1801)
    t = k / 1000
    e = np.exp(2 * rate * t)
    damp = 0.03 * e
    work = np.diff(e, prepend=0) + damp
    data = np.column_stack(
        (k, t, work, damp, e / 4, 3 * e / 4, work / 3, work * 2 / 3, 0 * t, t, -t)
    )

    def write():
        np.savetxt(
            tmp_path / "history.csv",
            data,
            delimiter=",",
            comments="",
            header="step,time_s,work_J,damping_J,kinetic_J,elastic_J,plunge_work_J,pitch_work_J,elastic_work_J,pitch_deg,plunge_m",
        )

    write()
    rec = energy_rate(tmp_path)
    assert rec["effective_rate_per_s"] == pytest.approx(rate, abs=1e-12)
    assert rec["relative_balance"] < 1e-13
    assert rec["relative_work_mismatch"] < 1e-14
    data[0, 2] += 0.1
    write()
    assert energy_rate(tmp_path)["relative_balance"] == pytest.approx(0.1 / e.max())
    data[9, 0] += 1
    write()
    with pytest.raises(ValueError, match="successive"):
        energy_rate(tmp_path)


def test_fit_instability_is_retained():
    def fit(rank, rate, freq):
        return dict(
            rank=rank,
            dominant_index=0,
            issues=[],
            oscillatory=[dict(growth_per_s=rate, frequency_Hz=freq)],
        )

    f = [fit(4, 0.1, 3.9), fit(6, -0.2, 2), fit(8, 0.2, 3.95)]
    r = assessment(
        dict(full=dict(fits=f), late=dict(fits=f), energy=dict(effective_rate_per_s=0.2))
    )
    assert r["rate_range_per_s"] == [-0.2, 0.2]
    assert r["reported"]["frequency_Hz"] == 2
    assert set(r["diagnostics"]) == {
        "frequency depends on fit",
        "growth sign depends on fit",
        "total energy trend differs",
    }
