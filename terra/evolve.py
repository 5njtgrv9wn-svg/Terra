"""Replay a physical wing history after each batch of topology updates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import peak_load, pockets
from .design import DesignControls, saved_wing_loads
from .layup import clamped_wing
from .mesh import compact_mesh
from .output import save_json, sha256
from .wing import WingCase
from .wing_clearance import retained


def _json(root, name):
    return json.loads((root / (name + ".json")).read_text())


def _evaluate(c, mesh, mask, nodes, loads):
    """Mean compliance at fixed loads using the zero-strain linear tangent."""
    full = mesh if mask.all() else compact_mesh(mesh, nodes, np.flatnonzero(mask))
    solid = clamped_wing(c, full)
    if mask.all():
        nodes = np.arange(len(mesh.points))
    unloaded = np.ones(len(mesh.points), bool)
    unloaded[nodes] = False
    if np.any(loads[:, unloaded]):
        raise ValueError("a design would drop a loaded node")
    f = loads[:, nodes]
    return float(np.mean([np.sum(row * solid.static(row)) for row in f]))


def _clearance_policy(min_separation, screen_pressure_Pa):
    """Return None if disabled, otherwise the minimum admissible projected ratio."""
    if min_separation is None and screen_pressure_Pa is None:
        return None
    if min_separation is None:
        min_separation = 0.0
    for value in (min_separation, screen_pressure_Pa):
        if value is not None and (
            not np.isscalar(value)
            or np.asarray(value).dtype.kind not in "iuf"
            or not np.isfinite(value)
        ):
            raise ValueError("clearance parameters must be finite scalars")
    if not 0 <= min_separation <= 1:
        raise ValueError("min_separation must be in [0, 1]")
    if screen_pressure_Pa is not None and screen_pressure_Pa <= 0:
        raise ValueError("screen_pressure_Pa must be positive")
    return float(min_separation)


def _screen(source, design, floor, pressure, output):
    """Use all saved loads, including startup, before spending a flow solve."""
    from .panel_audit import audit

    report = audit(source, design, pressure_Pa=pressure)
    cases = ("uniform", "static")
    limiting = min(cases, key=lambda k: report[k]["minimum"]["ratio"])
    ratio = report[limiting]["minimum"]["ratio"]
    passed = ratio > 0 and ratio >= floor
    report.update(required_ratio=floor, limiting_case=limiting, accepted=passed)
    save_json(output, report)
    if not passed:
        raise ValueError(
            f"cut fails {limiting} clearance screen with ratio {ratio:.6g} "
            f"(need a positive ratio >= {floor:.6g}, see {output.name})"
        )
    return ratio


def evolve(run, wing, design, cycles, *, source=None, min_separation=None, screen_pressure_Pa=None):
    """Alternate load estimation, optimization, deletion and fresh FSI reanalysis.

    All flow cases use the same time history starting at t=0. Only the
    fractional material distribution is propagated between design batches.
    """
    from .cli import execute

    floor = _clearance_policy(min_separation, screen_pressure_Pa)
    if type(cycles) is not int or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    if wing.get("kind") != "wing" or design.get("kind") != "wing-design":
        raise ValueError("expected a wing and a wing-design case")
    if set(design) - {
        "kind",
        "design",
        "first_step",
        "response_Hz",
        "spars",
        "ribs",
        "include_global_peak",
    }:
        raise ValueError("unknown wing-design parameter")
    c = WingCase(**{k: v for k, v in wing.items() if k != "kind"})
    if c.mount is not None:
        raise ValueError("design cycles require a clamped root")
    include_peak = design.get("include_global_peak", False)
    peak_load.check_option(c, include_peak)
    if floor is not None and c.section_only:
        raise ValueError("clearance screening requires a closed 3-D wing")
    first = design.get("first_step", c.steps // 2 + 1)
    if type(first) is not int or not 0 <= first <= c.steps:
        raise ValueError("first_step must lie in the simulation interval")
    frequency = design.get("response_Hz")
    if frequency is not None:
        from .harmonic_design import check_target, measured

        check_target(c, frequency, first)
        # Without an all-step projection the requested signal must be
        # resolved in the saved snapshots before starting the first solve.
        if not (
            frequency == c.gust_frequency_Hz
            and first == c.steps // 2 + 1
            and c.gust_amplitude_m_s
            and c.gust_cycles == 0
        ):
            from .harmonic_design import _sample_basis

            frames = np.unique(
                np.r_[np.linspace(1, c.steps, min(c.snapshots, c.steps), dtype=int), c.steps]
            )
            _sample_basis(c.dt * frames[frames >= first], frequency)
    mesh = c.structural_geometry
    base = clamped_wing(c, mesh)
    # Reserve every wet wall before starting an expensive flow solve.
    void, walls = pockets.masks(c)
    protected = retained(mesh.shape, design.get("spars", ()), design.get("ribs", ())) | walls
    budget = DesignControls(**design["design"]).optimizer(base, protected, void).budget
    masses = np.array([m.density for m in base.materials]) * base.volumes
    initial_mass = float(masses[~void].sum()) if void.any() else base.mass
    if source is None:
        current = run.path / "flow-000"
        execute(wing, current)
    else:
        current = Path(source)
        if _json(current, "status")["status"] != "complete" or _json(current, "case") != wing:
            raise ValueError("initial source must be a completed run of the same wing case")
        meta = _json(current, "metadata")
        if meta["restart_step"] or "design_sha256" in meta:
            raise ValueError("use the initial, full-envelope history as the source")
    batch = saved_wing_loads(c, mesh, current, first)
    old_samples, old_cells, old_nodes, steps = batch
    old_loads, old_steps, old_peak = peak_load.augment(c, mesh, current, batch, include_peak)
    if not np.array_equal(old_cells, ~void):
        raise ValueError("initial source must have the full design envelope")
    initial_cells, initial_nodes = old_cells, old_nodes
    run.metadata.update(
        initial_fields_sha256=sha256(current / "fields.npz"),
        steps=steps,
        load_case_count=len(old_steps),
        initial_mass_kg=initial_mass,
        initial_tip_m=_json(current, "summary")["peak_tip_m"],
        static_load_basis="end equilibrium",
        previous_loads="equal weight for each selected saved step",
        **budget.mass_record(protected),
    )
    if include_peak:
        run.metadata.update(
            initial_static_steps=old_steps,
            initial_global_peak=old_peak,
            previous_loads="equal weights on regular snapshots and the global peak, without duplicate steps",
            load_change_basis="common regular snapshots only",
        )
    if frequency is not None:
        run.metadata["response_Hz"] = frequency
        run.metadata["initial_harmonic_tip_m"] = measured(current, frequency, first)
    touched = np.zeros_like(old_cells)
    seed = None
    summary = []
    for i in range(1, cycles + 1):
        if np.linalg.norm(old_loads) == 0:
            raise ValueError("no nonzero sampled loads to optimize")
        design_dir = run.path / f"design-{i:03d}"
        flow_dir = run.path / f"flow-{i:03d}"
        opt = execute(design, design_dir, source=current, seed=seed)
        if floor is not None:
            ratio = _screen(
                current, design_dir, floor, screen_pressure_Pa, run.path / f"screen-{i:03d}.json"
            )
        # Fresh flow, fresh structural basis and fresh initial conditions.
        out = execute(wing, flow_dir, design=design_dir)
        batch = saved_wing_loads(c, mesh, flow_dir, first)
        samples, active, nodes, steps_now = batch
        loads, new_steps, new_peak = peak_load.augment(c, mesh, flow_dir, batch, include_peak)
        if not np.array_equal(steps, steps_now):
            raise ValueError("inconsistent sampling across design cycles")
        before = _evaluate(c, mesh, old_cells, old_nodes, old_loads)
        updated = _evaluate(c, mesh, active, nodes, loads)
        original = _evaluate(c, mesh, initial_cells, initial_nodes, loads)
        returned = active & ~old_cells
        if np.any(returned & ~touched):
            raise RuntimeError("unexpected material outside the original envelope")
        reference_norm = np.linalg.norm(old_samples)
        removed = old_cells & ~active
        touched |= removed
        row = dict(
            cycle=i,
            sampled_loads=len(old_steps),
            cells=int(active.sum()),
            removed=int(removed.sum()),
            regrown=int(returned.sum()),
            removed_kg=float(masses[removed].sum()),
            regrown_kg=float(masses[returned].sum()),
            mass_kg=opt["binary_mass_kg"],
            volume_fraction=opt["binary_volume_fraction"],
            moved_fraction=float(base.volumes[active ^ old_cells].sum() / base.volumes.sum()),
            final_density_change=opt["max_change_last"],
            prior_under_prior_loads_J=before,
            new_under_prior_loads_J=opt["binary_compliance_J"],
            new_under_updated_loads_J=updated,
            full_under_updated_loads_J=original,
            load_change_relative=(
                float(np.linalg.norm(samples - old_samples) / reference_norm)
                if reference_norm
                else None
            ),
            peak_tip_m=out["peak_tip_m"],
            peak_twist_deg=out["peak_twist_deg"],
            peak_stress_Pa=out["peak_stress_Pa"],
            stress_step=out["stress_step"],
            stress_cell_id=out["stress_cell_id"],
            stress_samples=out["stress_samples"],
            snapshot_peak_stress_Pa=out["snapshot_peak_stress_Pa"],
            max_coupling_ratio=out["max_ratio"],
        )
        if budget.is_mass:
            dry_mass = _json(flow_dir, "metadata")["structural_mass_kg"]
            if (
                not budget.within(active)
                or not np.isclose(dry_mass, masses[active].sum(), rtol=1e-11, atol=0)
                or not np.isclose(dry_mass, opt["binary_mass_kg"], rtol=1e-11, atol=0)
            ):
                raise ValueError("coupled wing mass disagrees with the physical design budget")
            row["mass_fraction"] = opt["binary_mass_fraction"]
        if include_peak:
            row.update(
                prior_peak_step=old_peak["step"],
                prior_peak_added=int(old_peak["added"]),
                updated_loads=len(new_steps),
                updated_peak_step=new_peak["step"],
                updated_peak_added=int(new_peak["added"]),
            )
        if floor is not None:
            row["screen_min_separation_ratio"] = ratio
        if frequency is not None:
            row.update(
                prior_harmonic_tip_m=measured(current, frequency, first),
                frozen_cut_harmonic_tip_m=opt["harmonic"]["cut_tip_m"],
                coupled_harmonic_tip_m=measured(flow_dir, frequency, first),
            )
        run.record(row)
        run.status("running", latest=row)
        summary.append(row)
        current, seed = flow_dir, design_dir
        old_loads, old_cells, old_nodes = loads, active, nodes
        old_samples, old_steps, old_peak = samples, new_steps, new_peak
    return dict(
        **budget.mass_record(protected),
        completed_cycles=cycles,
        history=summary,
        initial_mass_kg=initial_mass,
        final_mass_kg=summary[-1]["mass_kg"],
        final_design=seed.name,
        final_flow=current.name,
        distinct_cells_ever_removed=int(touched.sum()),
        last_mesh_unchanged=summary[-1]["removed"] + summary[-1]["regrown"] == 0,
        comparison="Static compliance uses a zero-strain tangent. The load samples change between cycles.",
    )
