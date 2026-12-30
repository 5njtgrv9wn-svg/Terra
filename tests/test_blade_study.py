"""Regression checks on the compact Re=100 evidence, no external flow library needed."""

import json
from pathlib import Path

import numpy as np
import pytest


def test_blade_archive():
    root = Path(__file__).resolve().parents[1]
    record = json.loads((root / "docs/studies/blade.json").read_text())
    target = record["target"]
    assert target == dict(CD=1.02, dx_over_b=2.34, drop_over_b=0.67)
    assert record["signed_columns"] == [
        "step",
        "tU_b",
        "drag_mN",
        "tip_x_mm",
        "tip_z_mm",
        "angle_rad",
    ]
    variants = ("", "-plate", "-fine", "-offset", "-reference")
    assert len(record["runs"]) == len(variants)
    baseline = record["runs"][0]
    for suffix, run in zip(variants, record["runs"]):
        for key in ("astra_sha256", "source_sha256"):
            assert run[key] == baseline[key]
            assert all(len(x) == 64 for x in run[key].values())
        cfg = json.loads((root / f"cases/blade-switch{suffix}.json").read_text())
        assert run["config"] == cfg
        assert run["steps"] == cfg["steps"]
        assert run["dt_s"] * cfg["steps"] == pytest.approx(3.75)
        assert run["dx_m"] * cfg["cells_per_width"] == pytest.approx(0.01)
        assert len(run["history_sha256"]) == 64
        sample = np.array(run["signed_samples"])
        np.testing.assert_allclose(sample[:, 1], [5, 10, 20, 40, 50, 60])
        np.testing.assert_allclose(sample[:, 0] * run["dt_s"] * 16, sample[:, 1])
        assert (sample[:, 2:5] * [1, 1, -1] > 0).all()
        c = run["comparison"]
        assert c["first_step"] == cfg["steps"] - c["window_steps"] + 1
        assert c["last_step"] == cfg["steps"]
        assert c["window_steps"] * run["dt_s"] == pytest.approx(0.625)
        for key, ref in target.items():
            mean = c["mean"][key]
            before = c["previous_mean"][key]
            assert c["relative_error"][key] == pytest.approx(mean / ref - 1)
            assert c["relative_mean_drift"][key] == pytest.approx(abs(mean - before) / ref)
        assert c["adjacent_means_stable"] == (max(c["relative_mean_drift"].values()) < 0.01)
        assert c["mean_signed_z_mm"] == pytest.approx(-10 * c["mean"]["drop_over_b"])
        assert c["mean_signed_x_mm"] == pytest.approx(10 * c["mean"]["dx_over_b"])
        assert c["mean_drag_mN"] == pytest.approx(6.4 * c["mean"]["CD"])
        assert run["coupling"]["max_ratio"] <= 1
        retries = run["retry"]
        assert 0 <= retries["refrozen_steps"] <= retries["retried_steps"] <= run["steps"]
        assert retries["max_geometry_error_dx"] <= 0.001
        assert retries["discarded_trials"] >= cfg["controls"]["max_iter"] * retries["retried_steps"]
        startup, late = run["ramp_slice"], run["late_slice"]
        assert startup["peak_density_step"] <= cfg["ramp_steps"]
        assert late["peak_density_step"] >= c["first_step"]
        for sample in (startup, late):
            low, mean, high = (
                sample[f"signed_density_{k}_at_peak"] for k in ("min", "mean", "max")
            )
            assert low <= mean <= high
            assert sample["max_density_departure"] == pytest.approx(max(abs(low), abs(high)))
            assert (
                sample["max_density_departure"]
                <= 1.000001 * run["coupling"]["snapshot_max_density_departure"]
            )
            assert sample["max_Mach"] <= 1.000001 * run["coupling"]["snapshot_max_lattice_mach"]
        wall = run["wall_audit"]
        assert wall["reference_volume_m3"] == pytest.approx(1.0e-6)
        expected = 1.25 if cfg["cells_per_width"] == 12 else 0.625
        assert wall["initial_site_volume_over_reference"] == pytest.approx(expected)
        assert wall["max_frame_volume_gap_m3"] <= wall["max_frame_volume_bound_m3"] + 1.0e-16
        assert wall["sampled_cut_sites"] == cfg["snapshots"] * run["shape"][0] * run["shape"][2]
        assert wall["cut_mask_differences"] == 0
        assert wall["farthest_different_site_m"] <= run["dx_m"] * (
            np.sqrt(2) * retries["max_geometry_error_dx"] + 1.0e-8
        )
        assert wall["max_wall_mass_closure_error_kg"] < 1.0e-18
        assert abs(wall["sum_wall_mass_correction_kg"]) <= wall["sum_abs_wall_mass_correction_kg"]
        frames = run["frame_audit"]
        assert frames["frames"] == cfg["snapshots"]
        assert frames["max_virtual_work_residual_Nm"] <= 2.0e-14
        assert frames["max_endpoint_power_error_W"] < 2.0e-12
        energy = frames["last_bending_J_by_quarter_from_root"]
        assert min(energy) > 0
        assert frames["last_lower_half_fraction"] == pytest.approx(sum(energy[:2]) / sum(energy))


def test_published_beam_and_plate_switch_evidence():
    root = Path(__file__).resolve().parents[1]
    beam, plate, fine, offset, large = json.loads((root / "docs/studies/blade.json").read_text())[
        "runs"
    ]
    first = beam["retry"]["first"]
    assert first["step"] == 1608
    assert first["sites"] == [504] and first["links"] == [4430, 4434]
    assert first["changes"] == 47 and first["exact_trials"] == 80
    refrozen = beam["retry"]["first_refrozen"]
    assert refrozen["step"] == 3520 and refrozen["closest_trial"] == 70
    assert refrozen["final_gap_dx"] <= 0.001 < refrozen["rejected_gap_dx"]
    for run in (beam, plate, fine):
        tip = run["late_tip_crossings"]
        assert tip["within_one_thousandth_dx_fraction"] == 1
        assert tip["matching_changes"] == tip["exact_crossings_without_occupancy_change"] > 0
        assert tip["mean_signed_CD_jump"] > 0
    np.testing.assert_allclose(
        [beam["comparison"]["mean_signed_z_mm"], plate["comparison"]["mean_signed_z_mm"]],
        [-8.800371, -7.507907],
        atol=1.0e-6,
    )

    for row in (beam, fine):
        assert row["wall_audit"]["late_cover_and_exposure_count"] == 0
        assert row["wall_audit"]["max_submitted_volume_fraction_change"] < 0.00018
        assert row["wall_audit"]["late_sum_abs_wall_mass_correction_kg"] > 0
    assert fine["late_tip_crossings"]["directed_links_for_horizontal_graze"] == 72
    assert offset["late_tip_crossings"]["within_one_thousandth_dx_fraction"] == 1
    np.testing.assert_allclose(
        np.subtract(offset["origin_m"], beam["origin_m"]), [0, 0, 0.25 * beam["dx_m"]]
    )
    a, b = [r["late_tip_crossings"]["mean_edge_z_m"] for r in (beam, offset)]
    assert b - a == pytest.approx(0.25 * beam["dx_m"], abs=0.002 * beam["dx_m"])
    assert beam["ramp_slice"]["peak_density_step"] == 800
    assert beam["ramp_slice"]["signed_density_min_at_peak"] > 0.04
    assert beam["late_slice"]["max_density_departure"] < 0.004

    for row in (beam, plate, fine, offset):
        assert row["comparison"]["adjacent_means_stable"]
    assert not large["comparison"]["adjacent_means_stable"]
    drift = large["comparison"]["relative_mean_drift"]
    assert drift["CD"] < 0.01 < drift["drop_over_b"]
    assert large["late_tip_crossings"]["within_one_thousandth_dx_fraction"] == 0
    assert large["wall_audit"]["late_cover_and_exposure_count"] == 192
