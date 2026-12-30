"""Rebuild every fluid and the clamped solid after moving the wetted skin."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import peak_load, pockets, shape_design
from .design import saved_wing_loads
from .layup import clamped_wing, material_summary
from .output import _json, numeric_history, save_json, sha256
from .wing import WingCase, _astra_sources, _markers, astra_module

_LIMITS = dict(
    max_tip_ratio="peak_tip_m", max_stress_ratio="peak_stress_Pa", min_lift_ratio="mean_lift_N"
)
_OBJECTIVES = ("compliance_J", "peak_tip_m", "peak_stress_Pa")


def _read(folder, key):
    return json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))


def _wing(config):
    if not isinstance(config, dict) or config.get("kind") != "wing":
        raise ValueError("expected a wing case")
    return WingCase(**{k: v for k, v in config.items() if k != "kind"})


@dataclass(frozen=True)
class _Options:
    first: int
    peak: bool
    objective: str
    bounds: dict
    backtracks: int
    redistribution: dict


def _options(c, design, cycles):
    if type(cycles) is not int or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    if not isinstance(design, dict) or design.get("kind") != "wing-shape":
        raise ValueError("expected a wing-shape case")
    if set(design) - {
        "kind",
        "redistribution",
        "first_step",
        "include_global_peak",
        "objective",
        "backtracks",
        *_LIMITS,
    }:
        raise ValueError("unknown wing-shape parameter")
    first = design.get("first_step", c.steps // 2 + 1)
    if type(first) is not int or not 1 <= first <= c.steps:
        raise ValueError("first_step must be a positive integer in the flow interval")
    peak = design.get("include_global_peak", False)
    peak_load.check_option(c, peak)
    objective = design.get("objective", "compliance_J")
    if objective not in _OBJECTIVES:
        raise ValueError(f"objective must be one of {_OBJECTIVES}")
    if (objective == "peak_stress_Pa" or "max_stress_ratio" in design) and not c.track_extrema:
        raise ValueError("stress objectives and limits require track_extrema")
    bounds = {k: design[k] for k in _LIMITS if k in design}
    for k, v in bounds.items():
        if type(v) not in (int, float) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be finite and positive")
    backtracks = design.get("backtracks", 0)
    if type(backtracks) is not int or not 0 <= backtracks <= 12:
        raise ValueError("backtracks must be an integer from 0 through 12")
    params = design.get("redistribution", {})
    if not isinstance(params, dict) or set(params) - {
        "lower",
        "upper",
        "move",
        "max_jump",
        "fixed",
    }:
        raise ValueError("invalid redistribution parameters")
    shape_design.validate(c, **params)
    return _Options(first, peak, objective, bounds, backtracks, params)


def _compliance(solid, loads):
    return float(np.mean([np.sum(f * solid.static(f)) for f in loads]))


def _check_snapshots(c, path, mesh, h, summary):
    """Check the simultaneous forces on each saved wall and the sampled tip motion."""
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        steps, f, u = data["step"], data["force"], data["u"]
        if u.shape != f.shape or not np.isfinite(u).all():
            raise ValueError("invalid wing displacements")
        at = h[steps - 1]
        tip = _markers(c, mesh)
        observed = np.asarray([tip(x) for x in u])
        if not np.allclose(observed, np.c_[at["tip_z_m"], at["twist_deg"]], rtol=1e-10, atol=1e-13):
            raise ValueError("wing snapshots disagree with tip history")
        stress = data["peak_von_mises"]
        if (
            stress.shape != (len(steps), len(mesh.cells))
            or not np.isfinite(stress).all()
            or np.any(stress < 0)
        ):
            raise ValueError("invalid wing stress snapshots")
        if c.track_extrema:
            if not np.allclose(stress.max(axis=1), at["cell_stress_Pa"], rtol=1e-10, atol=1e-9):
                raise ValueError("saved wing stresses disagree with history")
            values = h["cell_stress_Pa"]
            j = np.argmax(values)
            critical = (values[j], j + 1, h["stress_cell_id"][j], len(h))
        else:
            j, k = np.unravel_index(stress.argmax(), stress.shape)
            critical = (stress[j, k], steps[j], data["cell_ids"][k], len(steps))
        if critical != tuple(
            summary[k]
            for k in ("peak_stress_Pa", "stress_step", "stress_cell_id", "stress_samples")
        ):
            raise ValueError("wing stress peak disagrees with saved history")
        pulse = data["force_pulse"] if c.root_pulse is not None else np.zeros_like(f)
        outer = data["force_outer"] if any(p.filled for p in c.pockets) else f - pulse
    total = outer + pulse
    if (
        outer.shape != f.shape
        or pulse.shape != f.shape
        or not np.allclose(
            outer.sum(axis=1),
            np.c_[at["drag_N"], at["side_N"], at["lift_N"]],
            rtol=1e-10,
            atol=1e-13,
        )
    ):
        raise ValueError("exterior loads disagree with the accepted history")
    for pocket in c.pockets:
        if not pocket.filled:
            continue
        with np.load(path / f"pocket-{pocket.name}.npz", allow_pickle=False) as data:
            g = data["force"]
            if (
                not np.array_equal(data["step"], steps)
                or g.shape != f.shape
                or not np.allclose(
                    np.linalg.norm(g.sum(axis=1), axis=1),
                    at[f"{pocket.name}_resultant_N"],
                    rtol=1e-10,
                    atol=1e-13,
                )
            ):
                raise ValueError("interior loads disagree with the accepted history")
            total += g
    if not np.allclose(f, total, rtol=1e-10, atol=1e-13):
        raise ValueError("total loads disagree with the saved interface forces")


@dataclass
class _State:
    config: dict
    flow: str | None
    metrics: dict
    samples: np.ndarray
    loads: np.ndarray
    steps: np.ndarray
    info: dict


def _state(config, path, opt, *, external=False):
    c = _wing(config)
    status = _read(path, "status")
    if (
        status["status"] != "complete"
        or status["samples"] != c.steps
        or _read(path, "case") != config
    ):
        raise ValueError("expected a completed full history of the same wing")
    meta = _read(path, "metadata")
    if meta.get("restart_step") != 0 or "design_sha256" in meta:
        raise ValueError("reshaping requires an uncut wing from time zero")
    full = c.structural_geometry
    mesh = pockets.carve(c, full)
    solid = clamped_wing(c, mesh)
    if (
        not np.isclose(meta["structural_mass_kg"], solid.mass, rtol=1e-11, atol=0)
        or meta["material"] != json.loads(json.dumps(material_summary(solid), default=_json))
        or meta["lattice_dt_s"] != c.dt
        or meta["cells"] != len(solid.cells)
    ):
        raise ValueError("saved material, mass, cells or time step disagree with the wing")
    if meta.get("astra_sha256") != _astra_sources(astra_module(), c):
        raise ValueError("use the same ASTRA sources and binary for all shape trials")
    batch = saved_wing_loads(c, full, path, opt.first)
    samples, active, nodes, steps = batch
    ids = np.arange(len(mesh.points)) if mesh.node_ids is None else mesh.node_ids
    if not np.array_equal(nodes, ids) or not np.array_equal(active, ~pockets.masks(c)[0]):
        raise ValueError("reshaping requires the full envelope except the declared chambers")
    loads, static_steps, event = peak_load.augment(c, full, path, batch, opt.peak)
    summary = _read(path, "summary")
    h = numeric_history(path / "history.csv")
    if (
        not np.array_equal(h["step"], np.arange(1, c.steps + 1))
        or not np.allclose(h["time_s"], c.dt * h["step"], rtol=1e-10, atol=0)
        or np.any((h["ratio"] < 0) | (h["ratio"] > 1))
        or summary["max_ratio"] != max(h["ratio"])
        or summary["peak_tip_m"] != max(abs(h["tip_z_m"]))
        or summary["peak_twist_deg"] != max(abs(h["twist_deg"]))
    ):
        raise ValueError("inconsistent flow clock, convergence or peak motion")
    _check_snapshots(c, path, mesh, h, summary)
    compact = samples[:, nodes]
    metrics = dict(
        mass_kg=solid.mass,
        compliance_J=_compliance(solid, compact),
        mean_lift_N=float(np.mean(h["lift_N"][opt.first - 1 :])),
        mean_drag_N=float(np.mean(h["drag_N"][opt.first - 1 :])),
        tip_step=int(np.argmax(abs(h["tip_z_m"])) + 1),
        **{
            key: summary[key]
            for key in (
                "peak_tip_m",
                "peak_twist_deg",
                "peak_stress_Pa",
                "stress_step",
                "stress_cell_id",
                "stress_samples",
                "max_ratio",
            )
        },
    )
    info = dict(
        sample_steps=steps,
        proposal_steps=static_steps,
        global_peak=event,
        fields_sha256=sha256(path / "fields.npz"),
        history_sha256=sha256(path / "history.csv"),
        metadata_sha256=sha256(path / "metadata.json"),
    )
    return _State(
        config, None if external else path.name, metrics, compact, loads[:, nodes], steps, info
    )


def _decide(options, reference, prior, trial):
    issues = []
    key = options.objective
    if trial[key] >= (1.0 - 1e-10) * prior[key]:
        issues.append(key)
    for name, ratio in options.bounds.items():
        metric = _LIMITS[name]
        value = trial[metric]
        limit = ratio * reference[metric]
        if value < limit if name == "min_lift_ratio" else value > limit:
            issues.append(name)
    return issues


def _trial(run, initial, current, proposal, i, k, opt):
    from .cli import execute

    before = np.asarray(proposal["before"])
    factor = 0.5**k
    profile = before + factor * (np.asarray(proposal["after"]) - before)
    case = dict(current.config, section_thickness_scale=profile.tolist())
    c = _wing(case)
    shape_design.validate(c, **opt.redistribution)
    mesh = pockets.carve(c, c.structural_geometry)
    solid = clamped_wing(c, mesh)
    if not np.isclose(solid.mass, initial["mass_kg"], rtol=1e-10, atol=0):
        raise ValueError("remeshed wing changed the dry mass")
    frozen = _compliance(solid, current.samples)
    path = run.path / f"flow-{i:03d}-{k:02d}"
    execute(case, path)
    new = _state(case, path, opt)
    if not np.array_equal(new.steps, current.steps):
        raise ValueError("snapshot clock changed between trials")
    failures = _decide(opt, initial, current.metrics, new.metrics)
    change = np.linalg.norm(new.samples - current.samples)
    norm = np.linalg.norm(current.samples)
    dm = np.asarray(proposal["mass_gradient_kg"]) * (profile - before)
    row = dict(
        cycle=i,
        backtrack=k,
        fraction=factor,
        accepted=int(not failures),
        moved_kg=float(np.maximum(0, dm).sum()),
        prior_compliance_J=current.metrics["compliance_J"],
        frozen_compliance_J=frozen,
        load_change_N=float(change),
        # A zero reference has no useful relative error. Do not give it one.
        load_change_relative=float(change / norm) if norm else None,
        **new.metrics,
    )
    run.record(row)
    run.status("running", latest=row)
    return new, dict(
        **row,
        failed_checks=failures,
        flow=new.flow,
        source_flow=current.flow,
        section_thickness_scale=profile,
        mass_change_kg=dm,
        **new.info,
    )


def reshape(run, wing, design, cycles, *, source=None):
    """Update thickness by virtual work and retain only verified coupled improvements."""
    from .cli import execute

    c = _wing(wing)
    opt = _options(c, design, cycles)
    if source is None:
        origin = run.path / "flow-000"
        execute(wing, origin)
    else:
        origin = Path(source)
    current = _state(wing, origin, opt, external=source is not None)
    initial = current.metrics
    if "min_lift_ratio" in opt.bounds and initial["mean_lift_N"] <= 0:
        raise ValueError("min_lift_ratio requires a positive mean baseline lift")
    run.metadata.update(
        **current.info,
        source_external=source is not None,
        objective=opt.objective,
        first_step=opt.first,
        bounds=opt.bounds,
        stress_scope="all accepted steps" if c.track_extrema else "saved snapshots",
        proposal_loads="simultaneous end loads, including the global peak once"
        if opt.peak
        else "regular simultaneous end loads",
        comparison_loads="regular snapshots, equal weight, same material node indices",
        target_mass_kg=initial["mass_kg"],
    )
    attempts = []
    moved = 0.0
    completed = 0
    stop = "cycles_completed"
    save_json(run.path / "final-wing.json", current.config)
    for i in range(1, cycles + 1):
        proposal = shape_design.step(_wing(current.config), current.loads, **opt.redistribution)
        proposal.update(source_flow=current.flow, **current.info)
        save_json(run.path / f"proposal-{i:03d}.json", proposal)
        if proposal["status"] != "improved":
            stop = proposal["status"]
            break
        for k in range(opt.backtracks + 1):
            new, result = _trial(run, initial, current, proposal, i, k, opt)
            attempts.append(result)
            save_json(run.path / f"decision-{i:03d}-{k:02d}.json", result)
            if result["accepted"]:
                current = new
                completed += 1
                moved += result["moved_kg"]
                save_json(run.path / "final-wing.json", current.config)
                break
        else:
            stop = "no_acceptable_trial"
            break
    return dict(
        objective=opt.objective,
        completed_cycles=completed,
        requested_cycles=cycles,
        stop_reason=stop,
        initial=initial,
        final=current.metrics,
        final_flow=current.flow,
        total_moved_kg=moved,
        attempts=attempts,
        final_wing="final-wing.json",
    )
