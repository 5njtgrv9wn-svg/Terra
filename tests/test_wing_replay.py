"""Exercise the replay audit with real elastic time steps and synthetic surface forces."""

import json
import shlex
from pathlib import Path

import numpy as np
import pytest

from terra.harmonic_design import tip_measurement
from terra.manifold import inspect
from terra.mesh import compact_mesh, skin
from terra.output import save_json, sha256
from terra.solid import Newmark
from terra.wing import WingCase, build_wing
from terra.wing_clearance import WingClearance
from tools import wing_replay as replay


def test_matrix_preserves_timing_and_keeps_each_pilot_separate(tmp_path):
    out = tmp_path / "inputs"
    commands = replay.generate(out, levels=(16, 24), runs=tmp_path)
    assert len(commands) == 4 * 3 * 2 * 2
    assert len(list(out.glob("*.json"))) == 12
    assert any(
        "web-harmonic-design/design-003" in line and "replay-harmonic-final-n16-full" in line
        for line in commands
    )
    template = json.loads(replay.TEMPLATE.read_text())
    assert replay.case(16, 10) == template
    for name in ("n16-m10", "n24-m32", "n16-full", "n24-full"):
        raw = json.loads((out / (name + ".json")).read_text())
        raw.pop("kind")
        c = WingCase(**raw)
        assert c.steps * c.dt == pytest.approx(0.32)
        assert c.ramp_steps * c.dt == pytest.approx(0.032)
        assert c.wake_interval * c.dt == pytest.approx(0.00064)
        assert c.modes == (0 if "full" in name else int(name[-2:]))
        pilot = json.loads((out / ("pilot-" + name + ".json")).read_text())
        assert pilot["steps"] * c.dt == pytest.approx(0.00384)
        assert pilot["ramp_steps"] == c.ramp_steps
    with pytest.raises(FileExistsError):
        replay.generate(out)
    with pytest.raises(ValueError):
        replay.generate(tmp_path / "duplicate", modes=(0, 0))


@pytest.fixture
def root(tmp_path, monkeypatch):
    cfg = replay.case(16, 10)
    cfg.update(shape=[4, 4, 4], steps=64, ramp_steps=12, gust_frequency_Hz=2000, snapshots=33)
    template = tmp_path / "wing.json"
    save_json(template, cfg)
    monkeypatch.setattr(replay, "TEMPLATE", template)
    return tmp_path


def run(root, name, count, level=16):
    cfg = replay.case(level, count)
    path = replay._run(root, level, count, name)
    path.mkdir()
    save_json(path / "case.json", cfg)
    cfg.pop("kind")
    c = WingCase(**cfg)
    design, _ = replay.DESIGNS[name]
    digest = None
    if design:
        design = root / design
        design.mkdir(exist_ok=True, parents=True)
        save_json(design / "status.json", dict(status="complete"))
        save_json(design / "case.json", dict(kind="wing-design"))
        full = c.structural_geometry
        cells = np.flatnonzero(skin(full.shape))
        m = compact_mesh(full, np.unique(full.cells[cells]), cells)
        fixed = np.zeros(m.points.shape, bool)
        fixed[m.nodes("root")] = True
        np.savez(
            design / "binary.npz",
            points=m.points,
            cells=m.cells,
            cell_ids=m.cell_ids,
            node_ids=m.node_ids,
            fixed=fixed,
        )
        digest = sha256(design / "binary.npz")
    mesh, surface, solid = build_wing(c, design)
    basis = solid.modes(max(1, count))
    freq = basis[0]
    beta = c.zeta_first / (np.pi * freq[0])
    np.savez(path / "modes.npz", frequency=freq, shapes=basis[1])
    dyn = Newmark(solid, c.dt, beta=beta, modes=basis if count else None)
    state = dyn.initial()
    guard = WingClearance(mesh, surface)
    probe = tip_measurement(c, mesh)
    scale = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.span_m * c.chord_m
    amplitude = 1e-3 * probe
    steps = np.linspace(1, c.steps, c.snapshots, dtype=int)
    rows, frames = [], []
    for step in range(1, c.steps + 1):
        time = step * c.dt
        force = amplitude * np.sin(2 * np.pi * c.gust_frequency_Hz * time)
        state = dyn.trial(state, force)
        lift = force[:, 2].sum()
        row = dict(
            step=step,
            time_s=time,
            ratio=0.1,
            iterations=3,
            tip_z_m=np.sum(probe * state.u),
            lift_N=lift,
            CL=lift / scale,
            root_bending_Nm=lift * c.span_m,
            energy_error_J=0,
            inlet_p_Pa=10,
            upper_p_Pa=12,
        )
        if design:
            row["min_separation_ratio"] = guard(state.u)
        rows.append(row)
        if step in steps:
            frames.append((state.u, state.v, state.a, force, solid.fields(state.u).peak_von_mises))
    names = ("u", "v", "a", "force", "peak_von_mises")
    fields = {key: np.stack(v) for key, v in zip(names, zip(*frames))}
    np.savez(
        path / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        step=steps,
        **fields,
        node_ids=mesh.node_ids if design else np.arange(len(mesh.points)),
        cell_ids=mesh.cell_ids if design else np.arange(len(mesh.cells)),
    )
    np.savetxt(
        path / "history.csv",
        [list(r.values()) for r in rows],
        delimiter=",",
        header=",".join(rows[0]),
        comments="",
        fmt="%.17g",
    )
    np.savez(
        path / "harmonic-load.npz",
        first_step=c.steps // 2 + 1,
        last_step=c.steps,
        samples=c.steps // 2,
        frequency_Hz=c.gust_frequency_Hz,
        dt_s=c.dt,
        load_N=amplitude.astype(complex),
        variation_squared_N2=1,
        residual_squared_N2=0,
    )
    summary = dict(
        peak_stress_Pa=fields["peak_von_mises"].max(),
        peak_tip_m=max(abs(row["tip_z_m"]) for row in rows),
        max_iterations=3,
        max_ratio=0.1,
        max_energy_error_J=0,
        max_lattice_mach=0.1,
        peak_density_departure=0.02,
    )
    if design:
        low = min(rows, key=lambda row: row["min_separation_ratio"])
        summary.update(
            min_separation_ratio=low["min_separation_ratio"], min_separation_step=low["step"]
        )
    save_json(path / "summary.json", summary)
    save_json(path / "status.json", dict(status="complete", samples=c.steps))
    save_json(
        path / "metadata.json",
        dict(
            structural_mass_kg=solid.mass,
            dry_clamped_first_Hz=freq[0],
            frequencies_Hz=freq,
            rayleigh_s=beta,
            cells=len(mesh.cells),
            mechanics="linear",
            enhanced_strain=True,
            restart_step=0,
            design_sha256=digest,
            astra=c.flow_options,
            astra_sha256={"flow.cpp": "a" * 64},
        ),
    )
    return path


def test_full_and_modal_equilibrium_stress_frequency_and_guard(root):
    for count in (0, 10, 32):
        run(root, "harmonic", count)
    r = replay.audit(root, designs=("harmonic",))
    full = r["runs"]["harmonic-n16-full"]
    m10 = r["runs"]["harmonic-n16-m10"]
    assert full["free_dof_residual"] < 1e-8
    assert m10["free_dof_residual"] > 0.01
    assert m10["solved_space_residual"] < 1e-8
    assert full["min_separation_ratio"] <= full["sampled_min_separation_ratio"]
    assert full["amplitude_CL"] == pytest.approx(1e-3 / 0.432)
    assert full["accepted_steps"] == 64
    assert 0 < full["ramp"]["stress_step"] <= 12 < 32 < full["late"]["stress_step"]
    assert full["stress_cell_id"] == np.ravel_multi_index(full["stress_cell_ijk"], (4, 4, 4))
    assert r["modal_vs_full"]["harmonic-n16-m10"]["tip_m_percent"] == pytest.approx(
        (m10["tip_m"] / full["tip_m"] - 1) * 100
    )


def test_paired_grids_solid_reference_and_duplicate_ids(root):
    for level in (16, 24):
        for name in ("solid", "harmonic", "compliance"):
            run(root, name, 10, level)
    r = replay.audit(
        root, modes=(10,), levels=(16, 24), designs=("solid", "harmonic", "compliance")
    )
    assert r["identical_cell_ids"] == [["harmonic", "compliance"]]
    assert not r["modal_vs_full"]
    assert abs(r["n24_vs_n16"]["solid-n24-m10"]["amplitude_CL_percent"]) < 1e-8
    assert "min_separation_ratio" not in r["runs"]["solid-n16-m10"]
    assert r["runs"]["solid-n16-m10"]["sampled_min_separation_ratio"] > 0


def test_inconsistent_binary_history_fields_and_state_are_rejected(root):
    path = run(root, "harmonic", 0)

    def check(message):
        with pytest.raises(ValueError, match=message):
            replay.audit(root, modes=(0,), designs=("harmonic",))

    meta = json.loads((path / "metadata.json").read_text())
    save_json(path / "metadata.json", dict(meta, design_sha256="0" * 64))
    check("SHA")
    save_json(path / "metadata.json", meta)
    hist = path / "history.csv"
    old = hist.read_text()
    hist.write_text(old.replace("min_separation_ratio", "lost"))
    check("positive separation")
    hist.write_text(old)
    archive = path / "fields.npz"
    with np.load(archive) as data:
        fields = dict(data)
    for bad, msg in (
        (dict(a=fields["a"] * 0), "equilibrium"),
        (dict(cell_ids=fields["cell_ids"][::-1]), "cell_ids"),
        (dict(peak_von_mises=fields["peak_von_mises"] * 0.01), "stress"),
    ):
        np.savez(archive, **{**fields, **bad})
        check(msg)


def test_stress_cut_has_its_own_complete_run_matrix(tmp_path):
    commands = replay.generate(
        tmp_path / "stress", levels=(16, 24), designs=("stress",), runs=tmp_path
    )
    assert len(commands) == 12
    assert all("--design " + str(tmp_path / "stress-design") in line for line in commands)
    assert any(line.endswith("replay-stress-n16-m10") for line in commands)


def test_five_design_selection_and_missing_strict_cases(tmp_path):
    selection = dict(
        levels=(16, 24),
        designs=("solid", "harmonic", "harmonic-final", "compliance", "stress"),
        runs=tmp_path,
    )
    lines = replay.generate(tmp_path / "inputs", **selection)
    commands = [shlex.split(line) for line in lines]
    outputs = {Path(cmd[cmd.index("--out") + 1]) for cmd in commands}
    assert len(outputs) == len(commands) == 2 * 5 * 2 * 3
    strict = tmp_path / "replay-stress-n16-full"
    assert strict in outputs
    strict.mkdir()
    save_json(strict / "status.json", dict(status="failed", exception="ConvergenceError"))
    save_json(strict / "case.json", replay.case(16, 0))
    retry = replay.generate(tmp_path / "retry", retries=True, **selection)
    assert sum(line.startswith("# Missing strict trajectory") for line in retry) == 29
    (command,) = [shlex.split(line) for line in retry if not line.startswith("#")]
    assert Path(command[command.index("--design") + 1]) == tmp_path / "stress-design"
    assert Path(command[command.index("--out") + 1]) == tmp_path / "recovered-stress-n16-full"
    assert json.loads(Path(command[2]).read_text()) == dict(replay.case(16, 0), link_retry=True)


def _save_layout(root, name, mask, options):
    raw = replay.case(16, 10)
    raw.pop("kind")
    full = WingCase(**dict(raw, shape=mask.shape)).structural_geometry
    design = root / replay.DESIGNS[name][0]
    design.mkdir(parents=True, exist_ok=True)
    save_json(design / "status.json", dict(status="complete"))
    save_json(design / "case.json", dict(kind="wing-design", design=options))
    ids = np.flatnonzero(mask)
    cut = compact_mesh(full, np.unique(full.cells[ids]), ids)
    fixed = np.zeros(cut.points.shape, dtype=bool)
    fixed[cut.nodes("root")] = True
    np.savez(
        design / "binary.npz",
        node_ids=cut.node_ids,
        cell_ids=ids,
        points=cut.points,
        cells=cut.cells,
        fixed=fixed,
    )
    return full, cut


@pytest.mark.parametrize("name", ["harmonic-final", "clean-harmonic"])
def test_even_watertight_detached_body_is_rejected_in_archived_runs(tmp_path, name):
    mask = skin((7, 7, 7)).reshape(7, 7, 7)
    mask[3, 3, 3] = True
    full, cut = _save_layout(tmp_path, name, mask, dict(boundary="audit"))
    assert inspect(cut.cells)["manifold"]
    with pytest.raises(ValueError, match="face-connected"):
        replay._geometry(tmp_path, name, full)


def test_legacy_replay_audits_contacts_but_repaired_replay_rejects_them(tmp_path):
    mask = np.ones((7, 7, 7), dtype=bool)
    mask[2, 2, 2] = mask[3, 3, 2] = False
    for options in ({}, dict(boundary="audit")):
        full, cut = _save_layout(tmp_path, "stress", mask, options)
        with pytest.warns(RuntimeWarning, match="non-manifold"):
            mesh, _ = replay._geometry(tmp_path, "stress", full)
        np.testing.assert_array_equal(cut.cell_ids, mesh.cell_ids)
    for name, boundary in (("stress", "repair"), ("clean-stress", "audit")):
        full, _ = _save_layout(tmp_path, name, mask, dict(boundary=boundary))
        with pytest.raises(ValueError, match="non-manifold"):
            replay._geometry(tmp_path, name, full)
