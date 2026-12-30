"""Protocol, convex comparison, interpolation and matched design checks."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from terra.shape_design import step
from tools.taper_centered import (
    MESHES,
    SOURCE,
    TARGET,
    _archived,
    _rank,
    beam_optimum,
    box_gap,
    compare,
)
from tools.taper_check import beam, section, tip_force, wing

ARCHIVE = Path(__file__).parents[1] / "docs/studies/taper-centered.json"


def test_relaxed_gap_against_all_vertices_for_unequal_station_masses():
    s = np.array([0.72, 1.13, 1.1, 0.91])
    a = np.array([1.1, 0.7, 2.0, 0.31])
    g = np.array([2.0, -3.0, -0.75, 3.0])
    expected = 0.0
    # All but one station are at a bound at the vertices of this polytope.
    for free in range(len(s)):
        other = np.arange(len(s)) != free
        for vals in itertools.product([0.7, 1.3], repeat=3):
            x = np.zeros_like(s)
            x[other] = vals
            x[free] = (a @ s - a @ x) / a[free]
            if 0.7 <= x[free] <= 1.3:
                expected = max(expected, g @ (s - x))
    assert box_gap(s, a, g, 2) == pytest.approx(expected / 2, abs=1e-12)
    assert box_gap(s, a, 1.2 * a, 2) < 1e-14
    with pytest.raises(ValueError):
        box_gap(s, -a, g, 2)


def test_knot_minimum_is_feasible_and_satisfies_box_stationarity():
    solution = beam_optimum()
    s = solution["scales"]
    c = wing()
    g = beam(c, s)["gradient_J"]
    a = np.ones(9)
    a[[0, -1]] *= 0.5
    assert (a @ s) == pytest.approx(8.0, abs=1e-11)
    assert np.max(abs(np.diff(s))) < 0.30
    assert solution["continuous_bound"] < solution["compliance_fraction"] < 0.668
    benefit = -g / a
    # No infinitesimal feasible mass exchange from a donor can improve
    # the objective to more than the local solve's numerical tolerance.
    donors = benefit[s > 0.700001]
    receivers = benefit[s < 1.299999]
    assert receivers.max() - donors.min() < 5e-6 * benefit.max()


def test_original_history_inputs_are_checked(tmp_path):
    data = json.loads(SOURCE.read_text())
    for key, value in [("beam_fraction", 0.99), ("scales", [1.3] * 9)]:
        row = data["slender"]["optimization"]["history"][0]
        old = row[key]
        row[key] = value
        f = tmp_path / "mutated.json"
        f.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            _archived(f)
        row[key] = old


def test_repeat_coarse_comparison_and_exact_moment():
    saved = json.loads(ARCHIVE.read_text())
    expected = saved["slender"]["grids"][0]
    fresh = compare(wing(), saved["profiles"], 1.0)
    for mode in ("determinant", "centered"):
        for p in saved["profiles"]:
            for k in ("tip_m", "mass_kg", "frequency_Hz"):
                assert fresh[mode][p][k] == pytest.approx(expected[mode][p][k], rel=1e-6, abs=0)
    assert _rank(fresh["determinant"]) < 0 < _rank(fresh["centered"])
    assert fresh["determinant"]["pure_moment"]["extra_energy_fraction"] > 1
    assert abs(fresh["centered"]["pure_moment"]["moment_compliance_relative_error"]) < 1e-6


def test_archive_provenance_terminal_gradient_and_rank_reversals():
    study = json.loads(ARCHIVE.read_text())
    # The published source used LF. Permit git's CRLF translation at checkout.
    source = SOURCE.read_text(encoding="utf-8").encode("utf-8")
    assert hashlib.sha256(source).hexdigest() == study["original_sha256"]
    _, frozen = _archived(SOURCE)
    for name, s in frozen.items():
        np.testing.assert_array_equal(s, study["profiles"][name])
    search = study["centered_search"]
    history = search["history"]
    assert np.all(np.diff([r["compliance_fraction"] for r in history]) < 0)
    assert history[-2]["relative_gap"] > TARGET >= history[-1]["relative_gap"]
    assert history[-1]["scales"] == study["profiles"]["centered_stop"]
    assert history[12]["scales"] == study["profiles"]["centered_12"]
    c = wing(enhanced_strain="centered", section_thickness_scale=history[-1]["scales"])
    f = tip_force(c.structural_geometry, section(c))
    trial = step(c, f[None])
    np.testing.assert_allclose(
        trial["gradient_J"], search["stop_gradient_J"], rtol=2e-6, atol=1e-11
    )
    np.testing.assert_allclose(
        trial["mass_gradient_kg"], search["stop_mass_gradient_kg"], rtol=1e-12
    )
    assert trial["compliance_before_J"] == pytest.approx(search["stop_compliance_J"], rel=1e-6)
    gap = box_gap(
        history[-1]["scales"],
        search["stop_mass_gradient_kg"],
        search["stop_gradient_J"],
        search["stop_compliance_J"],
    )
    assert gap == pytest.approx(history[-1]["relative_gap"], abs=1e-12)
    rows = study["slender"]["grids"]
    assert [r["shape"][1] for r in rows] == list(MESHES)
    assert _rank(rows[0]["determinant"]) < 0 < _rank(rows[-1]["determinant"])
    for row in [*rows, study["short"]["grid"]]:
        assert _rank(row["centered"]) > 0
        assert abs(row["centered"]["pure_moment"]["moment_compliance_relative_error"]) < 1e-6
        for p in study["profiles"]:
            det, cen = row["determinant"][p], row["centered"][p]
            assert det["mass_kg"] == pytest.approx(cen["mass_kg"], rel=1e-12)
            assert det["tip_relative_error"] < cen["tip_relative_error"] < 0
            assert det["frequency_relative_error"] > cen["frequency_relative_error"] > 0
