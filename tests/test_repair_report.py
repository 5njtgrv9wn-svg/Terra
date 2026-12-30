"""Reject mixed intermediate runs and copies of the same cut in comparisons."""

from copy import deepcopy

import pytest

from tools.repair_report import LABELS, combine, table


def studies():
    def row(key):
        return dict(
            folder=key,
            steps=47,
            peak=dict(accepted_steps=47, stress_step=13, peak_stress_Pa=8, stress_cell_id=19),
            mass_kg=2.1 if key == "initial" else 2.0,
            cell_count=120,
            min_separation=0.98,
            peak_tip_m=0.08,
            first_mode_Hz=88,
            peak_stress_s=1e-3,
            late_tip_std_m=0.048,
            max_ratio=0.7,
            history_sha256=key,
            chambers={k: {} for k in ("front", "aft", "gas12") if k != "gas12" or key == "filled"},
        )

    def trace():
        return dict(
            step=[1, 13, 47],
            cell_stress_Pa=[1, 8, 3],
            tip_z_m=[0, 0.02, -0.08],
            min_separation_ratio=[1, 0.99, 0.98],
        )

    def pair(name):
        return dict(
            common=dict(lattice_dt_s=1e-6, source_sha256="software", astra_sha256="fluid"),
            runs=dict(initial=row("initial"), automatic=row("automatic"), repair=row(name)),
            cut_binary_sha256=name,
            seed_binary_sha256="seed",
            gap_target=0.95,
            gap_met=True,
            traces={k: trace() for k in ("initial", "automatic", "repair")},
            change=name,
            dry={"reference": name},
            changes={},
            differences={},
        )

    def dry(name):
        return dict(cut_binary_sha256=name, change=name, motion=dict(reference=name))

    gas = dict(
        common=dict(design_sha256="six", lattice_dt_s=1e-6, astra_sha256="fluid"),
        dry_source_sha256="software",
        filled_source_sha256="updated",
        trapped={"gas12": {}},
        runs=dict(dry=row("six"), filled=row("filled")),
        traces=dict(dry=trace(), filled=trace()),
        settings={},
        pilots={},
        differences={},
    )
    return pair("repair"), pair("six"), gas, dict(dry("repair"), layer_options={"6": dry("six")})


def test_join_all_physical_layouts():
    data = combine(*studies())
    assert list(data["runs"]) == list(LABELS)
    assert data["comparisons"]["six"]["initial"]["mass_kg"] == pytest.approx(-1 / 21)
    assert len(table(data).splitlines()) == 7


@pytest.mark.parametrize(
    "fault",
    ["seed", "duplicate", "trajectory", "digest", "clock", "peak", "ratio", "budget", "dry"],
)
def test_require_shared_sources_and_consistent_metrics(fault):
    a, b, gas, dry = deepcopy(studies())
    if fault == "seed":
        a["seed_binary_sha256"] = "another"
    elif fault == "duplicate":
        a["cut_binary_sha256"] = b["cut_binary_sha256"]
    elif fault == "trajectory":
        a["runs"]["initial"]["history_sha256"] = "different"
    elif fault == "digest":
        gas["runs"]["dry"]["history_sha256"] = "different"
    elif fault == "clock":
        gas["common"]["lattice_dt_s"] = 2e-6
    elif fault == "peak":
        gas["traces"]["filled"]["cell_stress_Pa"][2] = 11
    elif fault == "ratio":
        gas["runs"]["filled"]["max_ratio"] = 1.001
    elif fault == "budget":
        a["runs"]["repair"]["mass_kg"] = 2.01
    else:
        b["dry"] = {}
    with pytest.raises(ValueError):
        combine(a, b, gas, dry)
