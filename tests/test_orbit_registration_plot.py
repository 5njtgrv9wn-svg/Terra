"""Keep shifted load records, cycle means and reflected pairs together."""

import numpy as np
import pytest

from tools.beam_orbit import setup
from tools.orbit_registration import reflection
from tools.orbit_registration_plot import symmetry_table, verify


def _pair():
    ref = {"speed_m_s": 26.9922145284, "frequency_Hz": 7.120538829}
    data = dict(reference=ref, registrations={}, runs={}, reflection={})
    raw = {}
    w0 = dict(bending_J=3e-6, torsion_J=-2e-6, total_J=1e-6)
    for name, dz in (("minus", -0.25), ("base", 0.0), ("plus", 0.25)):
        s = setup(ref, "roma", 16, 0.05, offset=dz)
        n = s["steps_per_period"]
        assert not n % 2
        t = np.arange(4 * n) * 2 * np.pi / n
        lift = np.sin(t) + dz + 0.1
        cd = np.cos(2 * t)
        raw[name] = dict(CL=lift, CD=cd, **{f"Q{i}_Nm": lift for i in range(8)})
        w = {k: v * (1 + dz) for k, v in w0.items()}
        cycles = [
            dict(period=4 + i, exterior=w.copy(), exterior_nonharmonic_fraction=0.3)
            for i in range(4)
        ]
        channels = {k: dict(mean=v.mean(), rms=v.std()) for k, v in raw[name].items()}
        data["runs"][name] = dict(settings=s, channels=channels, cycles=cycles)
        data["registrations"][name] = dict(
            level=16,
            wall="roma",
            offset_dx=dz,
            mean_work_J=w,
            change_from_center_J={k: w[k] - w0[k] for k in w},
            mean_CL=lift.mean(),
            std_CL=lift.std(),
            mean_nonharmonic=0.3,
        )
    for x, y in (("base", "base"), ("plus", "minus")):
        data["reflection"][x] = dict(partner=y, signals=reflection(raw[x], raw[y], n))
    return data


def test_work_and_companions():
    record = _pair()
    x = verify(record)
    assert list(x) == ["minus", "base", "plus"]
    np.testing.assert_allclose(x["minus"], [0.75] * 4)
    assert "28.2843%" in symmetry_table(record)


@pytest.mark.parametrize("field", ["rms", "scale", "work", "partner", "shift", "mean", "period"])
def test_changed_record(field):
    data = _pair()
    test = data["reflection"]["plus"]
    row = data["registrations"]["plus"]
    if field == "rms":
        test["signals"]["CL"]["rms_components"]["variable"] = 1
    if field == "scale":
        test["signals"]["CD"]["rms_over_fluctuation"] = 1
    if field == "work":
        row["change_from_center_J"]["total_J"] *= -1
    if field == "partner":
        test["partner"] = "base"
    if field == "shift":
        row["offset_dx"] = 0.5
    if field == "mean":
        row["mean_CL"] += 1
    if field == "period":
        data["runs"]["plus"]["cycles"].pop()
    with pytest.raises(ValueError):
        verify(data)
