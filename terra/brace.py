"""Restore load paths in a wing cut under a fixed volume or dry mass budget.

Only the completed source wing supplies forces. Each proposed support layout
gets a new optimization, a physical cut and an independent static screen.
"""

from __future__ import annotations

import argparse
import gc
import json
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from . import manifold, pockets
from .budget import Budget
from .cli import execute, read_case
from .design import DesignControls
from .evolve import _clearance_policy
from .layup import clamped_wing
from .mesh import Mesh
from .output import save_json, sha256
from .panel_audit import _model, audit
from .wing import WingCase
from .wing_clearance import retained


def _deficit(model, u, floor):
    """Worst fractional shortfall at each (chord, span) node column.

    Include profile pairs, which can close even when all Hex8 columns are
    ordered. Distribute their shortfalls by absolute displacement weights,
    combining top and bottom contributions to the same column first.
    """
    g = model.guard
    loss = np.zeros(model.mesh.indices.shape[:2])

    def deficit(ratio):
        if not np.isfinite(ratio).all():
            raise ValueError("non-finite panel separation")
        # Exactly zero separation always fails, even at a zero requested floor.
        return np.maximum(floor - ratio, (ratio <= 0) * np.finfo(float).eps)

    np.maximum.at(loss, tuple(g.ijk[:, :2].T), deficit(g.ratios(u)))
    if g.map is not None:
        delta = np.einsum("ij,ij->i", g.map @ u, g.profile_direction)
        i, j, k = np.where(model.mesh.indices >= 0)
        columns = np.empty(len(model.mesh.points), dtype=int)
        columns[model.mesh.indices[i, j, k]] = np.ravel_multi_index((i, j), loss.shape)
        h = g.map.tocoo()
        weights = csr_matrix((abs(h.data), (h.row, columns[h.col])), shape=(len(delta), loss.size))
        scale = weights.sum(axis=1).A1
        if not (scale > 0).all():
            raise ValueError("empty wing profile separation map")
        w = weights.tocoo()
        np.maximum.at(loss.ravel(), w.col, w.data * (deficit(1 + delta) / scale)[w.row])
    return loss


def _states(c, source, folder, screen, config):
    """Full-space displacements for the two independently limiting loads."""
    full = c.structural_geometry
    with np.load(folder / "binary.npz", allow_pickle=False) as data:
        model = _model(c, full, data, design=config)
    with np.load(source / "fields.npz", allow_pickle=False) as data:
        step = screen["static"]["minimum"]["step"]
        f = np.zeros_like(full.points)
        if step in data["step"]:
            (index,) = np.flatnonzero(data["step"] == step)
            f[data["node_ids"]] = data["force"][index]
        else:
            event = screen.get("global_peak", {})
            if (
                event.get("step") != step
                or sha256(source / "envelope.npz") != event["envelope_sha256"]
            ):
                raise ValueError("inconsistent critical state in clearance screen")
            with np.load(source / "envelope.npz", allow_pickle=False) as a:
                f[data["node_ids"]] = a["critical_force"]
    # The audit already verified that no load is lost on removed nodes.
    p = screen["uniform"]["pressure_Pa"]
    a = model.solid.static(model.unit_load) * p
    b = model.solid.static(f[model.mesh.node_ids])
    return model, a, b


def _risk(c, source, folder, screen, config, floor):
    model, a, b = _states(c, source, folder, screen, config)
    return np.maximum(_deficit(model, a, floor), _deficit(model, b, floor))


def _restored_work(c, source, folder, first, config, initial_mask):
    """Locate restored load paths on the winner under the first cut's critical loads."""
    model, uniform, snapshot = _states(c, source, folder, first, config)
    ids = model.mesh.cell_ids
    new = np.flatnonzero(~initial_mask[ids])

    def measure(u):
        energy = model.solid.fields(u).energy
        total, restored = float(energy.sum()), float(energy[new].sum())
        return dict(
            minimum=model.minimum(u),
            strain_energy_J=total,
            restored_energy_J=restored,
            restored_energy_share=restored / total if total > 0 else None,
            peak_restored_cell_id=int(ids[new[energy[new].argmax()]]) if restored > 0 else None,
        )

    return dict(
        uniform=measure(uniform),
        static=dict(step=first["static"]["minimum"]["step"], **measure(snapshot)),
    )


def _proposals(layout, shape, wall, void, weights, budget, occupied, energy, loss, kind="volume"):
    """Score one-web additions by local gap coverage per reserved resource."""
    protected = retained(shape, *layout) | wall
    total = weights.sum()
    # Normalize before squaring to give more weight to severe shortfalls.
    if loss.max() == 0:
        return [], {}
    penalty = (loss / loss.max()) ** 2
    penalty /= penalty.sum()
    options, rejected = [], {}
    for axis, key in enumerate(("spars", "ribs")):
        for index in range(1, shape[axis] - 1):
            if index in layout[axis]:
                continue
            web = np.zeros(shape, bool)
            np.moveaxis(web, axis, 0)[index] = True
            line = web.ravel()
            required = protected | line
            fraction = weights[required].sum() / total
            missing = line & ~occupied
            reason = None
            if np.any(line & void):
                reason = "chamber"
            elif fraction > budget + 1e-12:
                reason = kind
            elif (required | void).all():
                reason = "no_design_cells"
            elif not missing.any():
                reason = "already_solid"
            if reason is None:
                # A restored through-thickness stack has four incident columns.
                holes = missing.reshape(shape).any(axis=2)
                affected = np.zeros_like(loss, bool)
                for i in (0, 1):
                    for j in (0, 1):
                        affected[i : i + shape[0], j : j + shape[1]] |= holes
                coverage = min(1.0, penalty[affected].sum())
                if not coverage:
                    reason = "no_direct_coverage"
            if reason is not None:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            # Energy on the existing web line includes both face sheets.
            # Its share can at most double a score. Only a full reoptimization
            # and physical cut decide whether the support works.
            share = energy[line].sum() / energy.sum()
            cost = weights[line & ~protected].sum() / total
            priority = coverage * (1 + share) / cost
            pair = list(layout)
            pair[axis] = tuple(sorted((*pair[axis], index)))
            options.append(
                dict(
                    layout=tuple(pair),
                    web=key,
                    index=index,
                    coverage=float(coverage),
                    energy_share=float(share),
                    added_protected_fraction=float(cost),
                    protected_fraction=float(fraction),
                    priority=float(priority),
                )
            )
    return sorted(options, key=lambda x: (-x["priority"], x["layout"])), rejected


def _prune(layout, fixed, shape, wall, weights, risk):
    """Try removing a redundant added web after passing both screens."""
    original = retained(shape, *layout) | wall
    options = []
    for axis, key in enumerate(("spars", "ribs")):
        for index in layout[axis]:
            if index in fixed[axis]:
                continue
            reduced = list(layout)
            reduced[axis] = tuple(i for i in reduced[axis] if i != index)
            required = retained(shape, *reduced) | wall
            # A neighboring web can support the same column. Prefer dropping
            # a line that leaves little observed shortfall uncovered.
            exposed = np.zeros_like(risk, bool)
            np.moveaxis(exposed, axis, 0)[index : index + 2] = True
            for direction, lines in enumerate(reduced):
                for other in lines:
                    np.moveaxis(exposed, direction, 0)[other : other + 2] = False
            uncovered = risk[exposed].sum() / risk.sum() if risk.sum() else 0.0
            cost = weights[original & ~required].sum() / weights.sum()
            options.append(
                dict(
                    layout=tuple(reduced),
                    web=key,
                    index=index,
                    exposed_share=float(uncovered),
                    added_protected_fraction=-float(cost),
                    protected_fraction=float(weights[required].sum() / weights.sum()),
                    priority=1.0 - float(uncovered),
                )
            )
    return sorted(options, key=lambda x: (-x["priority"], x["added_protected_fraction"]))


def _change(before, after, volume, energy, budget):
    """Actual differences in full-material cells on the original envelope."""
    added = np.flatnonzero(after & ~before)
    removed = np.flatnonzero(before & ~after)
    record = dict(
        restored_cell_ids=added.tolist(),
        removed_cell_ids=removed.tolist(),
        restored_m3=float(volume[added].sum()),
        removed_m3=float(volume[removed].sum()),
        restored_energy_share=float(energy[added].sum() / energy.sum()),
    )
    if budget.is_mass:
        record["restored_mass_kg"] = float(budget.weights[added].sum())
        record["removed_mass_kg"] = float(budget.weights[removed].sum())
    return record


def _physical(folder, summary, full, volume, required, void, budget):
    """Check the physical cut independently of its optimizer densities."""
    occupied = np.zeros_like(required)
    energy = np.zeros_like(volume)
    with np.load(folder / "binary.npz", allow_pickle=False) as data:
        ids = data["cell_ids"]
        occupied[ids] = True
        if (
            not np.array_equal(data["protected"], required[ids])
            or not occupied[required].all()
            or occupied[void].any()
        ):
            raise ValueError("cut lost a required web or filled a chamber")
        energy[ids] = data["energy_density_by_case"].mean(axis=0) * volume[ids]
    fraction = volume[occupied].sum() / volume.sum()
    compliance = summary["binary_compliance_J"]
    if budget.is_mass and not np.isclose(
        budget.weights[occupied].sum(), summary["binary_mass_kg"], atol=0, rtol=1e-11
    ):
        raise ValueError("inconsistent physical cut mass")
    if not (
        np.isclose(fraction, summary["binary_volume_fraction"], atol=1e-12, rtol=0)
        and 0 < fraction
        and budget.within(occupied)
        and np.isfinite(energy).all()
        and 0 < compliance < np.inf
        and np.isclose(2 * energy.sum(), compliance, atol=0, rtol=1e-6)
        and manifold.inspect(full.cells[occupied])["manifold"]
    ):
        raise ValueError("inconsistent binary volume, energy or boundary")
    return occupied, energy


class _Domain(NamedTuple):
    case: WingCase
    mesh: Mesh
    void: np.ndarray
    wall: np.ndarray
    volume: np.ndarray
    fixed: tuple
    budget: Budget


def _setup(source, design, replace_webs):
    if (
        not isinstance(design, dict)
        or design.get("kind") != "wing-design"
        or not isinstance(design.get("design"), dict)
        or set(design)
        - {"kind", "first_step", "design", "spars", "ribs", "response_Hz", "include_global_peak"}
    ):
        raise ValueError("expected a wing-design input with optimizer settings")
    controls = DesignControls(**design["design"])
    if controls.boundary == "audit":
        raise ValueError("choose boundary='repair' or 'require' to enforce a manifold cut")
    raw = read_case(source / "case.json")
    if raw.pop("kind") != "wing":
        raise ValueError("need a completed wing run")
    c = WingCase(**raw)
    if c.mount is not None or c.section_only:
        raise ValueError("need a clamped, closed three-dimensional wing")
    first = design.get("first_step", c.steps // 2 + 1)
    if type(first) is not int or not 0 <= first <= c.steps:
        raise ValueError("first_step must lie in the simulation interval")
    if design.get("response_Hz") is not None:
        from .harmonic_design import check_target

        check_target(c, design["response_Hz"], first)
    full = c.structural_geometry
    void, wall = pockets.masks(c)
    given = (design.get("spars", ()), design.get("ribs", ()))
    retained(c.shape, *given)  # Check indices before sorting or replacing them.
    fixed = ((), ()) if replace_webs else tuple(tuple(sorted(items)) for items in given)
    solid = clamped_wing(c, full)
    required = retained(c.shape, *fixed) | wall
    # Invalid constraints, including an impossible fixed starting layout,
    # must fail before spending any optimization iterations.
    budget = controls.optimizer(solid, required, void).budget
    return _Domain(c, full, void, wall, solid.volumes, fixed, budget)


def _rank(option):
    # Expand the closest parent first. A passing parent tries to release
    # redundant constraints before less successful alternatives are revisited.
    return (-option["parent_ratio"], -option["priority"], option["layout"])


def _choose(rows):
    valid = [row for row in rows if row["passed"]]
    if not valid:
        return None
    return min(
        valid,
        key=lambda row: (row["objective"], -row["ratio"], row["mass_kg"], row["trial"]),
    )


def _harmonic_inputs(source, enabled):
    if not enabled:
        return {}
    return {
        key: sha256(source / key)
        for key in ("metadata.json", "harmonic-load.npz")
        if (source / key).is_file()
    }


@contextmanager
def _report(path, report):
    save_json(path, report)
    try:
        yield
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc), selected=None)
        raise
    finally:
        save_json(path, report)


def _select(report, out, source, domain, masks):
    c, full, void, wall, volume, _, budget = domain
    best = _choose(report["trials"])
    if best is None:
        report["status"] = "no_feasible_cut_found"
        return
    folder = out / best["folder"]
    for root, name, digest in (
        (source, "case.json", report["source_case_sha256"]),
        (source, "fields.npz", report["source_fields_sha256"]),
        (folder, "binary.npz", best["binary_sha256"]),
        (folder, "case.json", best["case_sha256"]),
        (folder, "screen.json", best["screen_sha256"]),
        (folder, "summary.json", best["summary_sha256"]),
    ):
        if sha256(root / name) != digest:
            raise ValueError(f"{name} changed during support search")
    config = read_case(folder / "case.json")
    required = retained(c.shape, best["spars"], best["ribs"]) | wall
    summary = json.loads((folder / "summary.json").read_text())
    mask, energy = _physical(folder, summary, full, volume, required, void, budget)
    report["selected"] = dict(
        trial=best["trial"],
        folder=folder.name,
        case="selected.json",
        ratio=best["ratio"],
        objective=best["objective"],
        change_from_first=_change(masks[0], mask, volume, energy, budget),
        under_initial_critical_loads=_restored_work(
            c, source, folder, report["trials"][0], config, masks[0]
        ),
    )
    if budget.is_mass:
        report["selected"].update(mass_fraction=best["mass_fraction"], mass_kg=best["mass_kg"])
    save_json(out / "selected.json", config)
    report["status"] = "selected"


def search(
    source,
    design,
    out,
    *,
    trials=7,
    min_separation=0.95,
    pressure_Pa=None,
    replace_webs=False,
    progress=None,
):
    """Search full spars and ribs using a bounded number of physical cuts.

    `design` is a wing-design dictionary. A trial includes every specified
    optimizer update, plus the physical projection and full snapshot audit.
    Supplied web constraints remain mandatory unless explicitly replaced.
    """
    if type(trials) is not int or trials < 1 or type(replace_webs) is not bool:
        raise ValueError("use a positive trial count and a boolean replace_webs")
    if min_separation is None:
        raise ValueError("a minimum separation ratio is required")
    floor = _clearance_policy(min_separation, pressure_Pa)
    source, out = Path(source), Path(out)
    if out.exists():
        raise FileExistsError(f"choose a new output folder: {out}")
    domain = _setup(source, design, replace_webs)
    void = domain.void
    # Check the archive, all forces and mappings before the first optimization.
    initial = audit(
        source,
        pressure_Pa=pressure_Pa,
        include_global_peak=design.get("include_global_peak", False),
    )
    if initial["source_motion"]["minimum"]["ratio"] <= 0:
        raise ValueError("source contains a closed or reversed panel")
    with np.load(source / "fields.npz", allow_pickle=False) as data:
        source_mask = np.zeros_like(void)
        source_mask[data["cell_ids"]] = True
    harmonic = design.get("response_Hz") is not None
    out.mkdir(exist_ok=False, parents=True)
    report = dict(
        status="running",
        **({"global_peak": initial["global_peak"]} if "global_peak" in initial else {}),
        method="static clearance search on reoptimized physical wing cuts",
        source_case_sha256=initial["source_case_sha256"],
        source_fields_sha256=initial["source_fields_sha256"],
        harmonic_inputs=_harmonic_inputs(source, harmonic),
        source_full_envelope=bool(np.array_equal(source_mask, ~void)),
        source_motion=initial["source_motion"],
        source_snapshots=len(initial["snapshots"]),
        uniform_pressure_Pa=initial["uniform"]["pressure_Pa"],
        pressure_basis=initial["uniform"]["basis"],
        required_ratio=floor,
        trial_limit=trials,
        requested_design=design,
        replace_webs=replace_webs,
        objective="harmonic_cut_tip_m" if harmonic else "mean_static_compliance_J",
        trials=[],
        selected=None,
    )
    if domain.budget.is_mass:
        report["protected_fraction_basis"] = "reference_dry_mass"
        report["reference_mass_kg"] = domain.budget.reference
        report["mass_limit_kg"] = domain.budget.limit
    del initial
    with _report(out / "report.json", report):
        _search(domain, source, source_mask, out, report, pressure_Pa, progress)
    return report


def _search(domain, source, source_mask, out, report, pressure_Pa, progress):
    c, full, void, wall, volume, fixed, budget = domain
    design = report["requested_design"]
    harmonic = design.get("response_Hz") is not None
    floor = report["required_ratio"]

    def record(row):
        report["trials"].append(row)
        report["pending_layouts"] = len(pending)
        save_json(out / "report.json", report)
        if progress is not None:
            progress(row)

    def identity(layout):
        # Distinct web lists may reserve the same cells near chamber walls.
        return np.packbits(retained(c.shape, *layout) | wall).tobytes()

    start = dict(layout=fixed, parent=None, action="start", parent_ratio=1, priority=0)
    pending = {identity(fixed): start}
    seen = set()
    risk = np.zeros(full.indices.shape[:2])
    masks = []
    while pending and len(seen) < report["trial_limit"]:
        n = len(seen)
        proposal = min(pending.values(), key=_rank)
        layout = proposal["layout"]
        key = identity(layout)
        del pending[key]
        seen.add(key)
        config = dict(design, spars=list(layout[0]), ribs=list(layout[1]))
        folder = out / f"trial-{n:03d}"
        required = retained(c.shape, *layout) | wall
        gc.collect()
        try:
            summary = execute(config, folder, source=source)
        except ValueError as exc:
            # A failed physical projection is a rejected layout. A corrupt
            # archive, input mistake or solver fault must still stop the run.
            if not str(exc).startswith(
                (
                    "physical cut has a non-manifold edge or vertex",
                    "physical cut exceeds the volume budget",
                    "no manifold cut found within volume",
                    "boundary repair did not converge",
                    "support paths and protected cells exceed the volume budget",
                    "physical cut exceeds the mass budget",
                    "no manifold cut found within mass",
                    "support paths and protected cells exceed the mass budget",
                )
            ):
                raise
            masks.append(None)
            record(
                dict(
                    trial=n,
                    folder=folder.name,
                    proposal=proposal,
                    spars=config["spars"],
                    ribs=config["ribs"],
                    passed=False,
                    rejection=str(exc),
                )
            )
            continue
        screen = audit(source, folder, pressure_Pa=pressure_Pa)
        meta = json.loads((folder / "metadata.json").read_text())
        if (
            screen["source_fields_sha256"] != report["source_fields_sha256"]
            or screen["source_case_sha256"] != report["source_case_sha256"]
            or meta["load_sha256"] != report["source_fields_sha256"]
            or screen.get("global_peak") != report.get("global_peak")
            or (
                "global_peak" in report
                and any(
                    meta["global_peak"][k] != report["global_peak"][k]
                    for k in ("envelope_sha256", "history_sha256", "step")
                )
            )
            or _harmonic_inputs(source, harmonic) != report["harmonic_inputs"]
            or read_case(folder / "case.json") != config
        ):
            raise ValueError("source or design changed during support search")
        save_json(folder / "screen.json", screen)
        occupied, energy = _physical(folder, summary, full, volume, required, void, budget)
        masks.append(occupied)
        limiting = min(("uniform", "static"), key=lambda key: screen[key]["minimum"]["ratio"])
        ratio = screen[limiting]["minimum"]["ratio"]
        passed = ratio > 0 and ratio >= floor
        compliance = float(summary["binary_compliance_J"])
        objective = float(summary["harmonic"]["cut_tip_m"]) if harmonic else compliance
        if not 0 <= objective < np.inf:
            raise ValueError("invalid physical objective")
        parent = proposal["parent"]
        row = dict(
            trial=n,
            folder=folder.name,
            proposal=proposal,
            spars=config["spars"],
            ribs=config["ribs"],
            objective=objective,
            compliance_J=compliance,
            design_loads=len(summary["binary_case_compliance_J"]),
            protected_fraction=float(budget.weights[required].sum() / budget.reference),
            volume_fraction=float(summary["binary_volume_fraction"]),
            mass_kg=float(summary["binary_mass_kg"]),
            cells=int(occupied.sum()),
            binary_sha256=screen["design_binary_sha256"],
            case_sha256=screen["design_case_sha256"],
            summary_sha256=sha256(folder / "summary.json"),
            screen_sha256=sha256(folder / "screen.json"),
            static=screen["static"],
            uniform=screen["uniform"],
            limiting=limiting,
            ratio=ratio,
            passed=passed,
            change=_change(
                source_mask if parent is None else masks[parent], occupied, volume, energy, budget
            ),
        )
        if budget.is_mass:
            row["mass_fraction"] = float(summary["binary_mass_fraction"])
        if passed:
            options = _prune(layout, fixed, c.shape, wall, budget.weights, risk)
            action = "remove"
        else:
            loss = _risk(c, source, folder, screen, config, floor)
            risk = np.maximum(risk, loss)
            options, row["excluded"] = _proposals(
                layout,
                c.shape,
                wall,
                void,
                budget.weights,
                budget.fraction,
                occupied,
                energy,
                loss,
                budget.kind,
            )
            row["shortfall_columns"] = int(np.count_nonzero(loss))
            action = "add"
        row["alternatives"] = options
        for item in options:
            key = identity(item["layout"])
            new = dict(item, parent=n, parent_ratio=ratio, action=action)
            if key not in seen and (key not in pending or _rank(new) < _rank(pending[key])):
                pending[key] = new
        record(row)
    report["stop"] = "trial_limit" if pending else "no_more_proposals"
    if _harmonic_inputs(source, harmonic) != report["harmonic_inputs"]:
        raise ValueError("harmonic input changed during support search")
    _select(report, out, source, domain, masks)


def _progress(row):
    if "rejection" in row:
        print(f"{row['folder']}  rejected: {row['rejection']}", flush=True)
        return
    print(
        f"{row['folder']}  spars={row['spars']} ribs={row['ribs']}  "
        f"minimum={row['ratio']:.6g}  passed={row['passed']}  objective={row['objective']:.7g}",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m terra.brace", description=__doc__)
    parser.add_argument("source", type=Path, help="completed clamped 3-D wing run")
    parser.add_argument("design", type=Path, help="wing-design JSON case")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument(
        "--trials", type=int, default=7, help="optimization limit including baseline (default 7)"
    )
    parser.add_argument(
        "--min-separation",
        type=float,
        default=0.95,
        help="minimum loaded gap as a fraction of rest (default 0.95)",
    )
    parser.add_argument(
        "--pressure-pa", type=float, help="separate inward pressure in Pa (default ½ρU²)"
    )
    parser.add_argument(
        "--replace-webs", action="store_true", help="discard supplied spar/rib indices"
    )
    a = parser.parse_args(argv)
    try:
        result = search(
            a.source,
            read_case(a.design),
            a.out,
            trials=a.trials,
            min_separation=a.min_separation,
            pressure_Pa=a.pressure_pa,
            replace_webs=a.replace_webs,
            progress=_progress,
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    if result["selected"] is None:
        print(f"No passing cut found ({result['stop']}). See {a.out / 'report.json'}")
        return 1
    print(f"Selected {a.out / 'selected.json'} and {a.out / result['selected']['folder']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
