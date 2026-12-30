"""Exchange columns in an actual wing cut under several frozen surface loads.

The optimizer works on full-material connected Hex8 meshes. A column swap
at fixed chord preserves the cell count in every chord and material layer.
The archived fractional seed serves only to link the two viewer histories.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.ndimage import label

from . import manifold, pockets
from .design import DesignControls, _obj
from .harmonic_design import from_source
from .layup import clamped_wing, material_summary
from .mesh import compact_mesh
from .output import Run, save_json, sha256, write_vtu
from .panel_audit import PanelAudit, _case, _frames, _model
from .profile import sharp_skin
from .solid_archive import material_arrays
from .solid_hex import von_mises
from .wing import WingCase
from .wing_clearance import retained


@dataclass(frozen=True)
class StressControls:
    steps: tuple
    max_moves: int = 6
    active_fraction: float = 0.75
    near_best: float = 0.02
    target_Pa: float = 0.0

    def __post_init__(self):
        if (
            not isinstance(self.steps, (list, tuple))
            or len(self.steps) < 2
            or any(type(i) is not int or i <= 0 for i in self.steps)
            or list(self.steps) != sorted(set(self.steps))
        ):
            raise ValueError("supply increasing, distinct positive training steps")
        if (
            type(self.max_moves) is not int
            or self.max_moves < 1
            or not 0 < self.active_fraction <= 1
            or not 0 <= self.near_best < 1
            or not 0 <= self.target_Pa < np.inf
        ):
            raise ValueError("invalid stress search controls")


def _solve(mesh, solid, loads):
    """Order stations span-first to factor a narrow SPD band once per cut."""
    shape = tuple(n + 1 for n in mesh.shape)
    ids = np.arange(len(mesh.points)) if mesh.node_ids is None else mesh.node_ids
    i, j, k = np.unravel_index(ids, shape)
    order = np.lexsort((k, i, j))
    coords = np.arange(mesh.points.size).reshape(-1, 3)[order]
    free = coords[~solid.fixed[order]]
    stiffness = solid.K[free][:, free].tocoo()
    lower = stiffness.row >= stiffness.col
    offset = stiffness.row[lower] - stiffness.col[lower]
    width = int(offset.max()) + 1
    rhs = loads.reshape(len(loads), -1)[:, free].T
    if width * len(free) * 8 > 64 * 1024**2:
        u = np.stack([solid.static(f) for f in loads])
        sol = u.reshape(len(u), -1)[:, free].T
    else:
        band = np.zeros((width, len(free)), order="F")
        band[offset, stiffness.col[lower]] = stiffness.data[lower]
        factor = cholesky_banded(band, lower=True, overwrite_ab=True)
        sol = cho_solve_banded((factor, True), rhs)
        u = np.zeros((len(loads), mesh.points.size))
        u[:, free] = sol.T
        u = u.reshape(loads.shape)
    norm = np.linalg.norm(rhs, axis=0)
    error = np.linalg.norm(stiffness @ sol - rhs, axis=0)
    defect = float(np.max(error / np.maximum(norm, np.finfo(float).tiny)))
    if not np.isfinite(defect) or defect > 1e-6:
        raise ValueError("large static equilibrium residual on physical wing")
    return u, defect


@dataclass
class _Result:
    summary: dict
    stress: np.ndarray
    energy: np.ndarray
    u: np.ndarray
    compliance: np.ndarray


def _evaluate(c, full, binary, loads, steps):
    mesh = compact_mesh(full, binary.nodes, binary.cells)
    solid = binary.solid
    audit = PanelAudit(mesh, sharp_skin(mesh, c), solid)
    f = binary.restrict(loads)
    u, defect = _solve(mesh, solid, f)
    compliance = np.einsum("tij,tij->t", u, f)
    energy = np.empty((len(f), len(solid.cells)))
    stress = np.empty_like(energy)
    gaps = []
    for t, x in enumerate(u):
        e, s, w = solid.gauss(x)
        energy[t] = 0.5 * np.einsum("eqi,eqi,eq->e", e, s, w) / solid.volumes
        stress[t] = von_mises(s).max(axis=1)
        gaps.append(audit.minimum(x)["ratio"])
    if not np.allclose(2 * (energy @ solid.volumes), compliance, atol=1e-17, rtol=1e-6):
        raise ValueError("inconsistent load work and strain energy")
    i, j = np.unravel_index(stress.argmax(), stress.shape)
    cell = int(binary.cells[j])
    summary = dict(
        peak_stress_Pa=float(stress[i, j]),
        stress_cell_id=cell,
        stress_cell_ijk=list(map(int, np.unravel_index(cell, full.shape))),
        stress_step=int(steps[i]),
        min_separation_ratio=min(gaps),
        min_separation_step=int(steps[np.argmin(gaps)]),
        mean_compliance_J=float(compliance.mean()),
        late_mean_compliance_J=float(compliance[steps > c.steps // 2].mean()),
        max_relative_residual=defect,
    )
    return _Result(summary, stress, energy, u, compliance)


def _proposals(mask, protected, locked, peak, late, active_fraction, *, clean_cells=None):
    """Fill a column at the centre of a stressed bay, moving the weakest donor.

    A donor is ranked by its mean late elastic energy density over core cells.
    Never move a skin, protected web or newly constructed support. If the
    destination has a partial stack, the donor receives that exact stack.
    """
    walls = np.flatnonzero(protected.all(axis=(0, 2)))
    occupied = mask.all(axis=2)
    fixed = protected[:, :, 1:-1].any(axis=2) | locked
    for left, right in zip(walls[:-1], walls[1:]):
        if right == left + 1 or peak[:, left + 1 : right].max() < active_fraction * peak.max():
            continue
        for y in sorted({(left + right) // 2, (left + right + 1) // 2}):
            for i in np.flatnonzero(~(fixed[:, y] | occupied[:, y])):
                donors = np.flatnonzero(occupied[i] & ~fixed[i])
                if not len(donors):
                    continue
                rank = late[i, donors, 1:-1].mean(axis=1)
                for old in donors[np.lexsort((-donors, rank))]:
                    trial = mask.copy()
                    trial[i, [old, y]] = mask[i, [y, old]]
                    if (
                        clean_cells is not None
                        and not manifold.inspect(clean_cells[trial.ravel()])["manifold"]
                    ):
                        continue
                    if label(trial)[1] == 1:
                        yield (int(i), int(old), int(y)), trial
                        break
                    if clean_cells is None:
                        break


def _search(c, full, opt, initial, control, loads, steps, *, clean=False):
    key = np.isin(steps, control.steps)
    steps, loads = steps[key], loads[key]
    late = steps > c.steps // 2
    if len(steps) != len(control.steps) or not late.any() or late.all():
        raise ValueError("choose saved training steps in both halves of the complete history")
    shape = full.shape
    mask = initial.reshape(shape)
    locked = opt.void.reshape(shape).any(axis=2)
    trace = [initial.copy()]
    current = _evaluate(c, full, opt.cut(initial), loads, steps)
    records = [dict(move=0, **current.summary)]
    history = []
    for number in range(1, control.max_moves + 1):
        limit = current.summary["peak_stress_Pa"]
        if limit <= control.target_Pa:
            break
        peak = np.zeros(shape)
        work = np.zeros(shape)
        peak[mask] = current.stress.max(axis=0)
        work[mask] = current.energy[late].mean(axis=0)
        proposals = _proposals(
            mask,
            opt.solid.reshape(shape),
            locked,
            peak,
            work,
            control.active_fraction,
            clean_cells=full.cells if clean else None,
        )
        candidates = []
        for move, trial in proposals:
            cut = opt.cut(trial.ravel())
            if len(cut.dropped) or not np.isclose(
                opt.base.volumes[initial].sum(), cut.solid.volumes.sum(), atol=0, rtol=1e-11
            ):
                raise ValueError("exchange would lose material")
            result = _evaluate(c, full, cut, loads, steps)
            row = dict(move=number, exchange=move, **result.summary, accepted=False)
            history.append(row)
            if row["min_separation_ratio"] > 0 and row["peak_stress_Pa"] < limit:
                candidates.append((trial, row, result))
            del cut
        if not candidates:
            break
        best = min(row["peak_stress_Pa"] for _, row, _ in candidates)
        choices = [
            x for x in candidates if x[1]["peak_stress_Pa"] <= (1 + control.near_best) * best
        ]
        mask, selected, current = min(
            choices, key=lambda x: (x[1]["mean_compliance_J"], x[1]["peak_stress_Pa"])
        )
        selected["accepted"] = True
        records.append(selected)
        trace.append(mask.ravel().copy())
        i, _, y = selected["exchange"]
        locked[i, y] = True
    return trace, records, history


def _loads(folder, full, c):
    cfg, status = _case(folder, "wing")
    actual = WingCase(**cfg)
    if replace(actual, modes=c.modes, threads=c.threads) != c:
        raise ValueError("loads require the same wing and gust conditions")
    with np.load(folder / "fields.npz", allow_pickle=False) as data:
        source = _model(actual, full, data)
        steps, u, f = _frames(data, c, status["samples"], source.mesh.points.shape)
    if (
        status["samples"] != c.steps
        or np.any(u[:, source.solid.fixed])
        or np.any(f[:, source._inside])
    ):
        raise ValueError("need a complete clamped history with exterior or chamber loads only")
    for motion in u:
        source.guard(motion)
    loads = np.zeros((len(steps), *full.points.shape))
    nodes = source.mesh.node_ids
    loads[:, nodes] = f
    return steps, loads, nodes, actual.modes


def _seed(folder, c, full, config):
    with np.load(folder / "binary.npz", allow_pickle=False) as data:
        prior = _model(c, full, data, design=config)
        ids = prior.mesh.cell_ids
        mask = np.zeros(len(full.cells), bool)
        mask[ids] = True
        protected = retained(full.shape, config.get("spars", ()), config.get("ribs", ()))
        protected[ids] |= data["protected"]
    if label(mask.reshape(full.shape))[1] != 1:
        raise ValueError("seed must be face-connected")
    with np.load(folder / "evolution.npz", allow_pickle=False) as data:
        if not (
            np.array_equal(full.points, data["points"])
            and np.array_equal(full.cells, data["cells"])
            and np.array_equal(protected, data["protected"])
        ):
            raise ValueError("seed history disagrees with the prescribed envelope or protections")
        density = data["density"][-1]
    void, walls = pockets.masks(c)
    pockets.validate_cut(c, ids)
    opt = DesignControls(**config["design"]).optimizer(
        clamped_wing(c, full), protected | walls, void
    )
    opt.seed(density)
    opt.seed(mask.astype(float))
    return opt, mask, density


def _harmonic(c, excitation, binary):
    solid = binary.solid
    hz = float(solid.modes(1)[0][0])
    beta = c.zeta_first / (np.pi * hz)
    drive = replace(excitation.restrict(binary), beta=beta)
    tip, err, _ = drive.solve(solid)
    return dict(first_Hz=hz, rayleigh_s=beta, tip_m=abs(tip), relative_residual=err)


def _change(old, new, volume):
    added = np.flatnonzero(new & ~old)
    removed = np.flatnonzero(old & ~new)
    return dict(
        added_cell_ids=added,
        removed_cell_ids=removed,
        added_m3=volume[added].sum(),
        removed_m3=volume[removed].sum(),
    )


def _export(run, full, opt, trace, loads, results, cut, density, compliance):
    # The first recorded update reproduces the prior fractional-to-physical cut.
    # Later transitions have 0/1 fractions and explicitly exchange full material.
    data = np.stack([density, *trace])
    volumes = opt.base.volumes
    run.metadata.update(opt.budget.mass_record(opt.solid))
    mass_report = opt.budget.summary(opt.solid, data[-1], cut)
    changes = _change(trace[0], trace[-1], volumes)
    if opt.budget.is_mass:
        mass_report["mass_kg"] = cut.solid.mass
        changes.update(
            added_mass_kg=opt.budget.weights[changes["added_cell_ids"]].sum(),
            removed_mass_kg=opt.budget.weights[changes["removed_cell_ids"]].sum(),
        )
    for i, (old, new) in enumerate(zip(data[:-1], data[1:])):
        delta = new - old
        run.record(
            dict(
                iteration=i,
                compliance=compliance[i],
                added_volume=volumes @ np.maximum(0.0, delta),
                removed_volume=volumes @ np.maximum(0.0, -delta),
                max_change=np.max(abs(delta)),
                **opt.budget.change(old, new),
            )
        )
    id_case = int(results.stress.max(axis=1).argmax())
    u = results.u[id_case]
    fields = cut.solid.fields(u)
    force = cut.restrict(loads)
    reserved = opt.solid[cut.cells]
    np.savez_compressed(
        run.path / "binary.npz",
        node_ids=cut.nodes,
        cell_ids=cut.cells,
        points=cut.solid.points,
        cells=cut.solid.cells,
        fixed=cut.solid.fixed,
        protected=reserved,
        volume=cut.solid.volumes,
        **material_arrays(cut.solid),
        loads=force,
        displacement=u,
        energy_density_by_case=results.energy,
        peak_von_mises_by_case=results.stress,
        peak_von_mises=results.stress[id_case],
    )
    write_vtu(
        run.path / "binary.vtu",
        cut.solid,
        u,
        force=force[id_case],
        computed=fields,
        cell_data={"original_cell": cut.cells, "protected": reserved},
    )
    report = manifold.inspect(full.cells[cut.cells])
    _obj(run.path / "binary.obj", cut.solid, report)
    norms = np.linalg.norm(results.u, axis=2)
    load_id, node_id = np.unravel_index(norms.argmax(), norms.shape)
    np.savez_compressed(
        run.path / "evolution.npz",
        points=full.points,
        cells=full.cells,
        density=data,
        volume=volumes,
        **({"cell_mass_kg": opt.budget.weights} if opt.budget.is_mass else {}),
        protected=opt.solid,
        void=opt.void,
        baseline=loads,
        final_loads=loads,
        u=cut.expand(u),
        energy_density=np.bincount(cut.cells, fields.energy_density, len(volumes)),
        peak_von_mises=np.bincount(cut.cells, fields.peak_von_mises, len(volumes)),
    )
    return dict(
        **mass_report,
        binary_cutoff=None,
        binary_field_max_displacement_m=float(norms[id_case].max()),
        binary_max_displacement_m=float(norms.max()),
        binary_max_displacement_case_zero_based=int(load_id),
        binary_max_displacement_node_id=int(cut.nodes[node_id]),
        volume_fraction=cut.solid.volumes.sum() / volumes.sum(),
        binary_volume_fraction=cut.solid.volumes.sum() / volumes.sum(),
        binary_mass_kg=cut.solid.mass,
        binary_cells=len(cut.cells),
        binary_compliance_J=results.summary["mean_compliance_J"],
        binary_case_compliance_J=results.compliance,
        binary_field_case_zero_based=id_case,
        binary_change_from_seed=changes,
        initial_compliance_J=compliance[0],
        final_compliance_J=results.summary["mean_compliance_J"],
        full_mass_kg=opt.cut(~opt.void).solid.mass if opt.void.any() else opt.base.mass,
    )


def run_design(source, seed, out, control, *, checks=()):
    """Run a mass-preserving physical search, then verify on complete histories."""
    source, seed = Path(source), Path(seed)
    inputs, _ = _case(source, "wing")
    c = WingCase(**inputs)
    if (
        c.mount is not None
        or c.section_only
        or c.mechanics != "linear"
        or c.gust_frequency_Hz <= 0
        or c.shape[2] < 3
    ):
        raise ValueError("need a driven linear clamped 3-D wing with an interior")
    config, _ = _case(seed, "wing-design")
    case = dict(config, kind="wing-design", stress_search=asdict(control))
    with Run(out, case) as run:
        full = c.structural_geometry
        opt, mask, density = _seed(seed, c, full, config)
        steps, loads, nodes, _ = _loads(source, full, c)
        late = steps > c.steps // 2
        drive, fit = from_source(
            c, full, source, loads[late], steps[late], nodes, c.steps // 2 + 1, c.gust_frequency_Hz
        )
        run.metadata.update(
            case=inputs,
            steps=steps,
            material=material_summary(opt.base),
            harmonic_fit=fit,
            load_sha256=sha256(source / "fields.npz"),
            seed_binary_sha256=sha256(seed / "binary.npz"),
            seed_sha256=sha256(seed / "evolution.npz"),
            protected_cells=int(opt.solid.sum()),
            objective="minimize sampled peak von Mises stress by binary column exchanges",
        )
        policy = DesignControls(**config["design"]).boundary
        before = manifold.inspect(full.cells[mask])
        if policy != "audit" and not before["manifold"]:
            raise ValueError(
                "non-manifold stress seed, regenerate the physical design with boundary repair"
            )
        trace, accepted, candidates = _search(
            c, full, opt, mask, control, loads, steps, clean=policy != "audit"
        )
        save_json(run.path / "search.json", dict(accepted=accepted, trials=candidates))
        opt.seed(density)
        start, _ = _solve(full, opt.model(), loads)
        compliance = [float(np.einsum("tij,tij->", start, loads) / len(steps))]
        history = []
        for kept in trace:
            cut = opt.cut(kept)
            results = _evaluate(c, full, cut, loads, steps)
            compliance.append(results.summary["mean_compliance_J"])
            history.append(results.summary)
        if history[-1]["min_separation_ratio"] <= 0 or (
            len(trace) > 1 and history[-1]["peak_stress_Pa"] >= history[0]["peak_stress_Pa"]
        ):
            raise ValueError("selected cut failed the complete saved-load check")
        summary = _export(run, full, opt, trace, loads, results, cut, density, compliance)
        if not np.isclose(cut.solid.mass, opt.cut(mask).solid.mass, rtol=1e-11, atol=0):
            raise ValueError("mass changed in physical design")
        after = manifold.inspect(full.cells[cut.cells])
        if policy != "audit" and not after["manifold"]:
            raise ValueError("non-manifold cut after stress search")
        summary.update(
            binary_surface=dict(policy=policy, before=before, after=after),
            moves=len(trace) - 1,
            candidates=len(candidates),
            target_met=bool(
                control.target_Pa and history[-1]["peak_stress_Pa"] <= control.target_Pa
            ),
            accepted=accepted,
            all_snapshots=history,
            full=_evaluate(c, full, opt.cut(~opt.void), loads, steps).summary,
            harmonic={
                "frequency_Hz": c.gust_frequency_Hz,
                "full": _harmonic(c, drive, opt.cut(~opt.void)),
                "seed": _harmonic(c, drive, opt.cut(mask)),
                "cut": _harmonic(c, drive, cut),
            },
            checks=[],
        )
        for folder in map(Path, checks):
            extra_steps, extra, _, modes = _loads(folder, full, c)
            before = _evaluate(c, full, opt.cut(mask), extra, extra_steps).summary
            after = _evaluate(c, full, cut, extra, extra_steps).summary
            if after["min_separation_ratio"] <= 0:
                raise ValueError("cut lost clearance under additional check loads")
            summary["checks"].append(
                dict(
                    fields_sha256=sha256(folder / "fields.npz"),
                    case_sha256=sha256(folder / "case.json"),
                    modes=modes,
                    samples=len(extra_steps),
                    seed=before,
                    cut=after,
                )
            )
        save_json(run.path / "summary.json", summary)
    return summary
