"""Independent axial and dense-matrix references for dry wing verification."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from terra.materials import get_material
from terra.mesh import block
from terra.solid import Solid
from tools.mass_modes import _defects, _direct, _match_modes, _metric, _modal, _modes, _order


@pytest.mark.parametrize("axis", [0, 1])
def test_orthotropic_rod_modes_and_complex_axial_motion(axis):
    # Fixed transverse displacements impose uniaxial strain, so the
    # direction-specific constrained modulus is C_ii.
    law = get_material("im7-8552")
    length, width, n = 0.6, 0.004, 12
    mesh = block((length, width, width), (n, 1, 1))
    fixed = np.ones_like(mesh.points, bool)
    fixed[:, 0] = False
    fixed[mesh.nodes("x-")] = True
    rotation = np.eye(3) if axis == 0 else np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    s = Solid(mesh.points, mesh.cells, law, fixed, orientations=rotation)
    free = _order(mesh, s)
    k, m = (a[free][:, free] for a in (s.K, s.M))
    p = np.zeros_like(mesh.points)
    p[mesh.nodes("x+"), 0] = 0.25
    p = p.ravel()[free, None]
    w2, v, checks, static = _modes(k, m, 4, p)
    assert checks["max_relative_residual"] < 1.0e-7
    h = length / n
    e = law.stiffness()[axis, axis]
    phase = (2 * np.arange(4) + 1) * np.pi / (2 * n)
    exact = 6 * e * (1 - np.cos(phase)) / (law.density * h**2 * (2 + np.cos(phase)))
    assert_allclose(w2, exact, rtol=2.0e-8)
    assert_allclose(p.T @ static, length / (e * width**2), rtol=2.0e-9)
    # The mixed clamped/free chain has a half diagonal at the driven end.
    # Solve its scalar recurrence u_j = A sin(j theta) at a damped rate.
    frequency = 0.97 * np.sqrt(w2[0]) / (2 * np.pi)
    beta = 0.02 / np.sqrt(w2[0])
    omega = 2 * np.pi * frequency
    spring = (1 + 1j * beta * omega) * e * width**2 / h
    inertia = omega**2 * law.density * width**2 * h / 6
    a, b = spring - 2 * inertia, -spring - inertia
    theta = np.arccos(-a / b)
    end = np.sin(n * theta) / (a * np.sin(n * theta) + b * np.sin((n - 1) * theta))
    u, err, work = _direct(k, m, p, frequency, beta)
    assert err.max() < 1.0e-7
    assert_allclose(p.T @ u, end, rtol=1.0e-7)
    assert_allclose(work, -np.pi * end.imag, rtol=1.0e-7)
    plain, tail = _modal(w2, v, p, omega, beta, static)
    assert abs(p.T @ (tail - u)).item() < abs(p.T @ (plain - u)).item()
    with pytest.raises(ValueError, match="inconsistent modes"):
        _defects(k, m, w2 * 1.02, v)


def test_complex_banded_multi_rhs_against_dense():
    rng = np.random.default_rng(7342)
    n = 9
    a = rng.normal(size=(n, n))
    k = sparse.csr_matrix(a.T @ a + np.eye(n))
    m = sparse.diags(
        [np.full(n - 1, 0.1), np.arange(1, n + 1), np.full(n - 1, 0.1)], [-1, 0, 1], format="csr"
    )
    forces = rng.normal(size=(n, 3))
    omega, beta = 1.6, 0.021
    ref = np.linalg.solve((1 + 1j * beta * omega) * k.toarray() - omega**2 * m.toarray(), forces)
    u, err, work = _direct(k, m, forces, omega / (2 * np.pi), beta)
    assert_allclose(u, ref, rtol=1.0e-12)
    assert err.max() < 1.0e-12 and np.all(work > 0)
    w, v, _checks, static = _modes(k, m, 4, forces)
    _, rest = _modal(w, v, forces, 0, beta, static)
    assert_allclose(rest, static, rtol=1.0e-13, atol=1.0e-15)


def test_shared_mass_shape_matching_is_sign_invariant_and_one_to_one():
    mesh = block((0.1, 0.01, 0.01), (3, 1, 1))
    s = Solid(mesh.points, mesh.cells, get_material("al-6061-t6"), mesh.nodes("x-"))
    assert_allclose(_metric(s, np.ones(3)).toarray(), s.M.toarray(), rtol=1.0e-13)
    common = _metric(s, np.array([True, True, False]))
    assert common.sum() / 3 == pytest.approx(2 * s.mass / 3)
    ref = np.tile(np.eye(3), (len(s.points), 1))
    other = ref[:, [2, 0, 1]].copy() * [0.5, -1.0, 3.0]
    # Differing motion of a removed node outside the overlap cannot count.
    other.reshape(-1, 3, 3)[mesh.nodes("x+")] = 1.0e6
    fit = _match_modes(ref, other, common, count=3)
    assert_array_equal(fit["rank"], [2, 3, 1])
    assert_allclose(fit["mac"], 1.0)
    assert_allclose(fit["next_best_mac"], 0.0)
    with pytest.raises(ValueError, match="insufficient"):
        _match_modes(ref, np.zeros_like(other), common, count=3)


def test_saved_dry_replays_are_tied_to_the_static_specimens():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs/studies"
    data = json.loads((root / "mass-modes.json").read_text())
    ref = json.loads((root / "mass-budget.json").read_text())
    for key in ("steps", "source_fields_sha256", "source_case_sha256"):
        assert data[key] == ref[key]
    assert data["cut_sha256"] == {k: v["sha256"]["binary.npz"] for k, v in ref["cuts"].items()}
    assert_allclose(data["shell_mass_kg"], ref["envelope"]["protected_mass_kg"])
    base = data["cases"]["uncut"]
    assert base["archived_effective"]["corrected_mass_kg"] < base["mass_kg"]
    assert base["archived_effective"]["max_relative_residual"] < 1.0e-6
    for key, case in data["cases"].items():
        original = ref["envelope"] if key == "uncut" else ref["cuts"][key]
        assert_allclose(case["mass_kg"], original["mass_kg"], rtol=1.0e-11)
        freq = np.asarray(case["frequencies_Hz"])
        assert len(freq) == 36 and np.all(np.diff(freq) > 0)
        assert case["dry"]["max_relative_residual"] < 1e-6
        assert_allclose(case["rayleigh_s"] * np.pi * freq[0], data["first_mode_damping_ratio"])
        assert_allclose(np.sum(list(case["kinetic_fractions"].values()), axis=0), 1.0)
        captured = case["static_compliance_captured"]
        assert np.all(np.diff(captured) >= 0) and 0 < captured[0] < captured[-1] < 1
        for key2 in ("gust_rate", "uncut_first", "cut_probe"):
            rec = case[key2]
            assert rec["frequency_Hz"] == base[key2]["frequency_Hz"]
            assert_allclose(
                np.linalg.norm(rec["tip_amplitudes_m"]) / np.sqrt(3), rec["rms_of_tip_amplitudes_m"]
            )
            assert rec["max_relative_residual"] < 1.0e-6
            assert min(rec["input_work_per_cycle_J"]) > 0.0
            assert [d["modes"] for d in rec["truncation"]] == data["modal_orders"]
            ten = rec["truncation"][2]
            assert ten["tip_error"] < 0.005 and ten["displacement_error"] < 0.01
            assert ten["corrected_tip_error"] < ten["tip_error"]
        if key == "uncut":
            continue
        pair = case["from_uncut"]
        assert pair["rank"][3] == 6 and pair["mac"][3] > 0.999
        assert case["kinetic_fractions"]["chord"][5] > 0.98
        assert (
            case["cut_probe"]["rms_of_tip_amplitudes_m"]
            > base["cut_probe"]["rms_of_tip_amplitudes_m"]
        )
        assert (
            case["uncut_first"]["rms_of_tip_amplitudes_m"]
            < base["uncut_first"]["rms_of_tip_amplitudes_m"]
        )
        assert (
            case["cut_probe_fixed_beta"]["rayleigh_s"]
            == case["uncut_first_fixed_beta"]["rayleigh_s"]
        )
        assert_allclose(case["cut_probe_fixed_beta"]["rayleigh_s"], base["rayleigh_s"], rtol=1e-9)
