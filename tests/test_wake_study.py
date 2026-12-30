"""Independent force fitting, complete histories and consistent wake controls."""

from copy import deepcopy

import numpy as np
import pytest

from tools.wake_study import paired, signals
from tools.wing_matrix import matrix


def test_force_fit_and_inertia_sign(tmp_path):
    c = matrix([16], [], 5, boundary="radiation", collision="recursive")["rec-rad-gust-wake-16"]
    steps = np.arange(1, c["steps"] + 1)
    t = steps * c["lattice_speed"] * c["chord_m"] / (c["cells_per_chord"] * c["speed_m_s"])
    sine = np.sin(2 * np.pi * c["gust_frequency_Hz"] * t + 0.41)
    scale = c["rho_kg_m3"] * c["speed_m_s"] ** 2 * c["chord_m"] * c["span_m"] / 2
    zero = np.zeros_like(t)
    data = dict(
        step=steps,
        time_s=t,
        CL=sine,
        CD=0.1 * sine,
        upstream_z_m_s=0.3 * sine,
        lift_N=scale * sine,
        tip_z_m=1.2e-4 * sine + 0.3e-4 * t,
        ratio=0.5 + zero,
        energy_error_J=zero,
        kinetic_J=zero,
        elastic_J=sine**2,
        CL_exterior_estimate=0.95 * sine,
        interior_inertia_lift_N=-0.05 * scale * sine,
    )

    def read():
        np.savetxt(
            tmp_path / "history.csv",
            np.column_stack(list(data.values())),
            delimiter=",",
            header=",".join(data),
            comments="",
        )
        return signals(tmp_path, c)

    result = read()
    assert result["tip_z_m"]["forced"]["amplitude"] == pytest.approx(1.2e-4)
    assert result["exterior_CL"]["forced"]["amplitude"] == pytest.approx(0.95)
    assert result["CL"]["forced"]["phase_deg"] == pytest.approx(np.rad2deg(0.41))
    data["interior_inertia_lift_N"] *= -1
    with pytest.raises(ValueError, match="displaced mass"):
        read()
    data["ratio"][0] = 1.01
    with pytest.raises(ValueError, match="unconverged"):
        read()


def test_paired_requires_identical_grids():
    cfg = matrix([16], [], 5, boundary="radiation", collision="recursive", wall="sharp")
    p = "sharp-rec-rad-"
    a = dict(
        case=cfg[p + "gust-wake-16"],
        wake=dict(
            z_over_c=[0],
            window_s=[0.16, 0.32],
            span_sites=64,
            box_width_over_c=4,
            stations=[dict(x_over_c=1.75, residual_energy_over_U2=0.01)],
        ),
        response=dict(exterior_CL=dict(forced=dict(amplitude=0.1))),
    )
    b = deepcopy(a)
    b["case"] = cfg[p + "rigid-gust-wake-16"]
    b["response"]["exterior_CL"]["forced"]["amplitude"] = 0.08
    assert paired(a, b)["exterior_CL_ratio"] == pytest.approx(1.25)
    b["wake"]["z_over_c"][0] += 0.001
    with pytest.raises(ValueError, match="sampling"):
        paired(a, b)
    b["case"]["speed_m_s"] += 0.1
    with pytest.raises(ValueError, match="inputs"):
        paired(a, b)
