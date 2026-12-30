"""Keep work, motion, reference and grid labels matched in the published table."""

import numpy as np
import pytest

from tools.beam_orbit import setup
from tools.beam_orbit_plot import summarize, table


def _fixture(wall="roma", level=16):
    ref = {"speed_m_s": 27.0, "frequency_Hz": 7.0}
    cfg = setup(ref, wall, level, 0.05)
    n = cfg["steps_per_period"]
    scale = 2e-4
    cycles = []
    for i in range(4):
        total = (i - 2) * 1e-6
        w = dict(bending_J=4e-6, torsion_J=total - 4e-6, total_J=total)
        cycles.append(
            dict(
                period=4 + i,
                raw=w.copy(),
                exterior=w,
                vortex=dict(bending_J=3e-6, torsion_J=-3e-6, total_J=0),
                balance=dict(
                    work_balance_eta=total / (scale * n * np.sin(2 * np.pi / n)),
                    remaining_relative_load=0.3,
                    dry_inertial_scale_J=scale,
                ),
                relative_error_compliance_norm=0.7,
            )
        )
    case = dict(settings=cfg, cycles=cycles, work_mean_J=-0.5e-6, work_max_J=1e-6, work_min_J=-2e-6)
    return dict(reference=ref, runs={"a": case})


def test_signed_work_and_labels_are_reconstructed():
    study = _fixture()
    study["runs"]["b"] = _fixture("sharp", 24)["runs"]["a"]
    study["runs"]["c"] = _fixture("bao5", 16)["runs"]["a"]
    rows = summarize(study)
    assert list(rows) == [(16, "roma"), (16, "bao5"), (24, "sharp")]
    text = table(rows)
    assert "| Sharp | 24 | +4.000 | -4.500 | -0.500 | -2.000 to +1.000 |" in text
    assert "70.0%" in text
    study["runs"]["d"] = _fixture()["runs"]["a"]
    with pytest.raises(ValueError, match="duplicate"):
        summarize(study)


@pytest.mark.parametrize("key", ["work", "clock", "shift", "eta", "totals"])
def test_decline_inconsistent_records(key):
    study = _fixture()
    row = study["runs"]["a"]
    if key == "work":
        row["cycles"][0]["exterior"]["bending_J"] *= -1
    elif key == "clock":
        row["cycles"].pop()
    elif key == "shift":
        row["settings"]["beam"]["offset_dx"] = 0.25
    elif key == "eta":
        row["cycles"][0]["balance"]["work_balance_eta"] *= -1
    else:
        row["work_mean_J"] = 1e-5
    with pytest.raises(ValueError):
        summarize(study)
