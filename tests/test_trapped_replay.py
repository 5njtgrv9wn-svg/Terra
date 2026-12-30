"""Independent single-system checks. No live fluid simulation or saved study required."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from terra.coupling import Controls, Coupled
from terra.output import save_json, sha256
from terra.panel_audit import _unit_load
from terra.solid import Newmark
from terra.wing import WingCase, build_wing
from tools.trapped_replay import (
    Reference,
    _forcing,
    _frozen,
    _interval_audit,
    _live_peaks,
    _live_trace,
    _pulse,
    compact,
    compare,
    control,
    live,
    model,
    run,
    trace,
)


def example(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / "cases/wing-enclosed-impulse.json").read_text())
    shape = (6, 7, 4)
    cfg["shape"] = shape
    front = cfg["pockets"][0]
    front["cells"] = [[1, 1, 1], [2, 3, 3]]
    specs = [front]
    for i, (x, y) in enumerate([(3, 1), (2, 4)]):
        ids = np.ravel_multi_index([[x, x, x + 1], [y, y + 1, y], [1, 1, 1]], shape)
        specs.append(
            dict(
                name=f"air{i}",
                cells=[[x, y, 1], [x + 2, y + 2, 2]],
                cell_ids=ids.tolist(),
                rho_kg_m3=1.2,
                sound_m_s=340.0 + i,
                initial_Pa=0.0,
            )
        )
    cfg["pockets"] = specs
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    case = tmp_path / "air.json"
    save_json(case, cfg)
    mesh = build_wing(c)[0]
    design = tmp_path / "design"
    design.mkdir()
    np.savez(
        design / "binary.npz",
        points=mesh.points,
        cells=mesh.cells,
        node_ids=mesh.node_ids,
        cell_ids=mesh.cell_ids,
    )
    return case, design


def test_one_block_agrees_with_tight_multi_region_advance(tmp_path):
    c, _, surface, solid, regions, _ = model(*example(tmp_path))
    beta = 4e-6
    ref = Reference(solid, regions, c.dt, beta)
    dynamics = Newmark(solid, c.dt, beta=beta)
    system = Coupled(
        dynamics,
        dynamics.initial(),
        regions,
        controls=Controls(
            rtol=1e-10, velocity_atol=1e-13, force_atol=1e-14, displacement_atol=1e-17
        ),
    )
    pattern = 100 * _unit_load(surface)
    prior = np.zeros_like(pattern)
    for j in range(12):
        current = pattern * np.sin(0.4 * (1 + j))
        ref.advance((0.5 * (prior + current)).ravel()[solid.free])
        result = system.advance(current)
        np.testing.assert_allclose(ref.displacement(), result.state.u, rtol=1e-8, atol=1e-16)
        np.testing.assert_allclose(ref.v, result.state.v.ravel()[solid.free], rtol=1e-8, atol=1e-11)
        for r in regions:
            np.testing.assert_allclose(
                ref.p[ref.zones[r.name]], r.flow.pressure, atol=1e-9, rtol=1e-8
            )
        assert ref.energy() + ref.dissipation == pytest.approx(ref.work, rel=1e-10)
        assert max(abs(ref.mass_defect())) < 1e-9
        prior = current


def test_second_order_against_continuous_time_matrix_exponential(tmp_path):
    """A wall DOF per cavity keeps the exact first-order system small."""
    _, _, _, solid, regions, _ = model(*example(tmp_path))
    active = []
    for r in regions:
        weights = trace(r)[:, solid.free].power(2).sum(axis=0).A1
        active.append(solid.free[weights.argmax()])
    assert len(set(active)) == 2
    solid.free = np.array(active)
    force = np.array([1e-3, -4e-4])
    T, beta = 8e-6, 4e-6
    ref = Reference(solid, regions, T, beta)
    M, K, D, H, A = (x.toarray() for x in (ref.M, ref.K, ref.D, ref.H, ref.A))
    # Time is t/T. State is [u/T, v, psi/T, p, 1]. The final entry supplies
    # constant forcing. A spatially uniform potential shift leaves p unchanged.
    n, m = len(M), len(H)
    generator = np.zeros((2 * (n + m) + 1,) * 2)
    u, v = slice(n), slice(n, 2 * n)
    psi, p = slice(2 * n, 2 * n + m), slice(2 * n + m, -1)
    generator[u, v] = np.eye(n)
    generator[v, u] = -(T**2) * np.linalg.solve(M, K)
    generator[v, v] = -T * beta * np.linalg.solve(M, K)
    generator[v, p] = T * np.linalg.solve(M, D.T)
    generator[v, -1] = T * np.linalg.solve(M, force)
    generator[psi, p] = -np.eye(m)
    generator[p, psi] = T**2 * np.linalg.solve(H, A)
    generator[p, v] = -T * np.linalg.solve(H, D)
    exact = expm(generator)[:, -1]
    errors = []
    for steps in (64, 128, 256, 512, 1024):
        solver = Reference(solid, regions, T / steps, beta)
        for _ in range(steps):
            solver.advance(force)
        errors.append(
            [
                np.linalg.norm(values - exact[indices]) / np.linalg.norm(exact[indices])
                for values, indices in [(solver.u / T, u), (solver.v, v), (solver.p, p)]
            ]
        )
    errors = np.array(errors)
    np.testing.assert_allclose(errors[:-1] / errors[1:], 4.0, rtol=0.04)
    assert errors[-1].max() < 1e-4


def test_mixed_interval_and_endpoint_forces_match_production_newmark(tmp_path):
    """Replay both forcing clocks using the exact endpoint acoustic wall load."""
    c, _, surface, solid, regions, _ = model(*example(tmp_path))
    beta = 4e-6
    ref = Reference(solid, regions, c.dt, beta)
    dyn = Newmark(solid, c.dt, beta=beta)
    exterior = 1200 * _unit_load(surface)
    # Independent spatial pattern on a patch, with a nonzero precharge.
    perturbation = np.zeros_like(exterior)
    perturbation[solid.points[:, 1] > 0.08] = exterior[solid.points[:, 1] > 0.08]
    previous = 0.35 * perturbation
    endpoint = np.zeros_like(exterior)
    state = dyn.initial(force=previous)
    for j in range(12):
        new = exterior * np.sin(0.35 * (j + 1))
        interval = perturbation * np.cos(0.85 * (j + 1))
        ref.advance((interval + 0.5 * (endpoint + new)).ravel()[solid.free])
        force = np.ascontiguousarray(interval + new)
        force.ravel()[solid.free] += ref.D.T @ ref.p
        state = dyn.trial_interval(state, force, interval - previous)
        assert np.linalg.norm(state.u - ref.displacement()) < 1e-9 * np.linalg.norm(ref.u)
        assert np.linalg.norm(state.v.ravel()[solid.free] - ref.v) < 1e-9 * np.linalg.norm(ref.v)
        previous, endpoint = interval, new


def test_force_reconstruction_preserves_every_recorded_impulse_and_total_area():
    steps = np.array([1, 4, 9])
    outer = np.array([[0.1, 2.0], [1.0, 4.0], [3.0, 2.0]])
    inner = np.array([[3.0, 2.0], [4.0, 2.0], [0.5, 6.0]])
    history = _frozen(steps, outer, inner, inner[0] - 0.1, 0.1)
    expected = None
    for ratio in (1, 2, 4, 8):
        h = 0.1 / ratio
        f = np.stack([history(i * h, h) for i in range(9 * ratio)])
        frame = f.reshape(9, ratio, -1).mean(axis=1)
        if expected is not None:
            np.testing.assert_allclose(frame, expected, rtol=1e-14)
        expected = frame
        for i, s in enumerate(steps):
            start = np.zeros(2) if i == 0 else outer[i - 1]
            width = 1 if i == 0 else s - steps[i - 1]
            average = outer[i] - 0.5 * (outer[i] - start) / width
            np.testing.assert_allclose(frame[s - 1] - average, inner[i])
        pulse = _pulse(0.113, inner[1])
        np.testing.assert_allclose(
            h * sum(pulse(i * h, h) for i in range(9 * ratio)), 0.113 * 0.5 * inner[1]
        )


def test_archive_metrics_and_input_mismatch(tmp_path):
    case, design = example(tmp_path)
    folders = [tmp_path / f"trial-{i}" for i in range(3)]
    for dt, folder in zip((2.0, 1.0, 0.5), folders):
        run(case, design, folder, dt_us=dt, end_us=48.0, pulse_us=24.0)
    audit = compare(folders[::-1])
    assert audit["reference_dt_s"] == pytest.approx(5e-7)
    a, b, c = audit["levels"]
    assert (
        b["common_clock_errors"]["tip_m"]["max_abs"] < a["common_clock_errors"]["tip_m"]["max_abs"]
    )
    assert c["max_energy_error_fraction"] < 1e-10
    assert len(c["gases"]) == 2
    packed = compact({"test": folders})
    level = packed["studies"]["test"]["levels"][0]
    assert level["local_peak"]["zone"] in packed["zones"]
    assert level["peak_abs_Pa"] == [g["peak_abs_Pa"] for g in a["gases"].values()]
    assert level["common_clock_worst"]["nodes_Pa"]["max_abs"] == max(
        p["nodes_Pa"]["max_abs"] for p in a["common_clock_errors"]["pressure"].values()
    )
    with pytest.raises(ValueError, match="unknown study"):
        compact({"test": folders}, {"invalid": tmp_path})
    for gas in c["gases"].values():
        assert 0 < gas["peak_abs_mean_Pa"] <= gas["peak_abs_Pa"]
    with pytest.raises(ValueError, match="distinct"):
        compare(folders + [folders[0]])
    other = tmp_path / "other"
    run(case, design, other, dt_us=1.0, end_us=48.0, pulse_us=12.0)
    with pytest.raises(ValueError, match="matched"):
        compare([folders[0], other])
    with pytest.raises(ValueError, match="divide"):
        run(case, design, tmp_path / "bad", dt_us=1.5, end_us=48.0, pulse_us=12.0)
    (folders[0] / "series.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        compare(folders)
    summary = folders[1] / "summary.json"
    invalid = json.loads(summary.read_text())
    invalid["gases"]["air0"]["peak_abs_mean_Pa"] = 0
    save_json(summary, invalid)
    with pytest.raises(ValueError, match="pressure envelope"):
        compare(folders[1:])


def test_control_removes_and_reapplies_all_prescribed_gas_pressures(tmp_path):
    case, design = example(tmp_path)
    trial, fine = tmp_path / "baseline", tmp_path / "fine"
    wet = run(case, design, trial, dt_us=2, end_us=48, pulse_us=24)
    run(case, design, fine, dt_us=1, end_us=48, pulse_us=24)
    result = control(case, design, trial)
    dry = result["cases"]["traction_free"]
    replayed = result["cases"]["recorded_pressure"]
    assert result["max_difference_from_monolithic"]["stress_Pa"] < 1e-5
    assert replayed["peak_stress"]["Pa"] == pytest.approx(wet["peak_stress"]["Pa"])
    assert result["peak_added_abs_Pa"] == {k: g["peak_abs_Pa"] for k, g in wet["gases"].items()}
    assert replayed["gas_work_J"] < 0
    assert result["final_acoustic_energy_J"] == pytest.approx(
        -replayed["gas_work_J"], rel=1e-8, abs=1e-18
    )
    assert dry["gas_work_J"] == 0
    c, mesh, surface, solid, _, freq = model(case, design)
    dyn = Newmark(solid, c.dt, beta=c.zeta_first / (np.pi * freq))
    mean, _ = _forcing(c, mesh, surface, solid, design, None, 24e-6, False)
    state = dyn.initial()
    prior = np.zeros_like(solid.points)
    peak = 0
    for j in range(wet["steps"]):
        current = np.zeros(solid.points.shape)
        current.ravel()[solid.free] = mean(j * c.dt, c.dt)
        state = dyn.trial_interval(state, current, current - prior)
        peak = max(peak, solid.fields(state.u).peak_von_mises.max())
        prior = current
    assert dry["peak_stress"]["Pa"] == pytest.approx(peak, rel=1e-8)
    with pytest.raises(ValueError, match="every time step"):
        control(case, design, fine)
    with pytest.raises(ValueError, match="same-cut"):
        live([trial, fine], tmp_path, tmp_path)
    path = tmp_path / "control.json"
    save_json(path, result)
    packed = compact({"pulse": [trial, fine]}, controls={"pulse": path})
    assert packed["studies"]["pulse"]["control"]["series_sha256"] == wet["series_sha256"]
    save_json(path, dict(result, series_sha256="invalid"))
    with pytest.raises(ValueError, match="traction control"):
        compact({"pulse": [trial, fine]}, controls={"pulse": path})


def test_interval_audit_checks_stored_combined_force(tmp_path):
    steps = np.array([1, 4, 9])
    x = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    outer = np.zeros((len(steps), len(x), 3))
    outer[:, 1, 1] = 2 * steps
    total = outer + 5
    average = total.copy()
    average[:, 1, 1] -= 1
    average[-1, 1, 0] += 1.25
    average[:, 0] = 99  # fixed nodes do no work
    path = tmp_path / "fields.npz"
    np.savez(path, step=steps, points=x, force_outer=outer, force=total, increment_force=average)
    source = dict(fields_sha256=sha256(path))
    load = dict(kind="same_cut", step=steps.tolist(), source=source)
    early = _interval_audit(load, 4, tmp_path)
    assert early["samples"] == 2
    assert early["free_components_N"]["max_abs"] == 0
    assert _interval_audit(load, 9, tmp_path)["free_components_N"]["max_abs"] == 1.25
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="archived forces"):
        _interval_audit(load, 9, tmp_path)


def test_live_trace_distinguishes_matched_window_and_full_record(tmp_path):
    path = tmp_path / "history.csv"
    header = (
        "step,time_s,ratio,tip_z_m,cell_stress_Pa,stress_cell_id,stress_gauss,"
        "min_separation_ratio,gas_mean_Pa,gas_peak_Pa\n"
    )
    rows = (
        "1,2e-6,0.7,-0.2,2400,14,5,0.99,-4,5\n"
        "2,4e-6,0.9,0.1,3100,12,4,0.97,5,6\n"
        "3,6e-6,1.0,0.3,2500,10,1,0.94,3,3\n"
    )
    path.write_text(header + rows)
    trace = _live_trace(path, ["gas"], 2e-6, 3)
    first = _live_peaks(trace, 2)
    assert first["peak_tip_abs_m"] == 0.2
    assert first["peak_tip_step"] == 1
    assert first["peak_stress"] == {"Pa": 3100, "gauss": 4, "step": 2, "cell_id": 12}
    assert first["min_gap"] == 0.97
    assert _live_peaks(trace, 3)["peak_tip_abs_m"] == 0.3
    for bad in ("3,6e-6,1.2", "2,6e-6,1.0", "3,7e-6,1.0"):
        path.write_text(header + rows.replace("3,6e-6,1.0", bad))
        with pytest.raises(ValueError, match="inconsistent live"):
            _live_trace(path, ["gas"], 2e-6, 3)
