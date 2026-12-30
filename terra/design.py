"""Load-path evolution for blocks, wet sleeves and internal wing structures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csgraph

from . import manifold, pockets
from .budget import requested
from .layup import clamped_wing, material_summary
from .materials import get_material
from .mesh import block, boundary_faces, compact_mesh, tube
from .output import sha256, write_vtu
from .solid import Solid
from .solid_archive import material_arrays
from .topology import Topology, face_graph
from .tube import TubeCase, tube_solve, tube_supports
from .wing import WingCase
from .wing_clearance import retained


@dataclass(frozen=True)
class DesignControls:
    volume_fraction: float | None = None
    filter_radius_m: float | None = None
    iterations: int | None = None
    move: float = 0.2
    penalty: float = 3.0
    minimum: float = 1.0e-6
    boundary: str = "repair"
    mass_fraction: float | None = None
    mass_limit_kg: float | None = None

    def __post_init__(self):
        requested(self.volume_fraction, self.mass_fraction, self.mass_limit_kg)
        if self.filter_radius_m is None:
            raise ValueError("filter_radius_m is required")
        if self.boundary not in ("repair", "require", "audit"):
            raise ValueError("boundary must be repair, require or audit")
        if type(self.iterations) is not int or self.iterations <= 0:
            raise ValueError("positive number of design updates required")

    def optimizer(self, solid, protected, void=None):
        return Topology(
            solid,
            self.volume_fraction,
            self.filter_radius_m,
            mass_fraction=self.mass_fraction,
            mass_limit_kg=self.mass_limit_kg,
            solid=protected,
            void=void,
            move=self.move,
            minimum=self.minimum,
            penalty=self.penalty,
        )


def _select(opt, required):
    """Reserve required cells, then fill the remaining budget by density group."""
    rho, weights = opt.density, opt.budget.weights
    free = ~(required | opt.void)
    budget = opt.budget.available(required, bridges=True)
    if not free.any():
        return required.copy(), None
    groups = np.round(rho[free], 10)
    levels, inv = np.unique(groups, return_inverse=True)
    levels_cost = np.bincount(inv.ravel(), weights=weights[free])
    cost = np.cumsum(levels_cost[::-1])[::-1]
    feasible = (cost <= budget) & (levels > 0.0)
    if not feasible.any():
        return required.copy(), None
    level = levels[np.flatnonzero(feasible)[0]]
    selected = required.copy()
    selected[free] = groups >= level
    return selected, float(np.min(rho[selected & free]))


def _binary(opt):
    """Keep a load path to each attachment even when a scalar cutoff loses it.

    Use a face graph only within the given design envelope. Connecting cells
    consume the full cell cost. Recompute the threshold under that budget
    and let Topology.cut verify actual support, connectivity and retention.
    """
    required = opt.solid.copy()
    selected, cutoff = _select(opt, required)
    graph = face_graph(opt.base.cells)
    _, labels = csgraph.connected_components(graph[selected][:, selected], directed=False)
    if len(np.unique(labels[required[selected]])) <= 1:
        return opt.cut(selected), cutoff, np.empty(0, dtype=int)
    # The nearest connection is inexpensive in dense cells and expensive
    # in void-like regions. The small positive floor favors short paths.
    weights = opt.budget.weights
    cost = (0.03 + (1.0 - opt.density) ** 2) * weights / weights.mean()
    cost[opt.void] = np.inf
    weighted = graph.astype(float)
    weighted.data = cost[weighted.indices]
    while True:
        count, part = csgraph.connected_components(graph[required][:, required], directed=False)
        if count == 1:
            break
        indices = np.flatnonzero(required)
        start = part == np.argmax(np.bincount(part))
        targets = indices[~start]
        dist, parents, _ = csgraph.dijkstra(
            weighted, indices=indices[start], min_only=True, return_predecessors=True
        )
        node = targets[np.argmin(dist[targets])]
        if not np.isfinite(dist[node]):
            raise ValueError("no face path to all protected cells in the design envelope")
        while node >= 0:
            required[node] = True
            node = parents[node]
    selected, cutoff = _select(opt, required)
    return opt.cut(selected), cutoff, np.flatnonzero(required & ~opt.solid)


def _obj(path, solid, report=None):
    faces = boundary_faces(solid.cells)
    with Path(path).open("w", encoding="utf-8") as f:
        print("# Terra Hex8 cell faces, metres", file=f)
        if report and not report["manifold"]:
            print(
                "# WARNING: non-manifold boundary. Shared nodes can transfer force at an edge or corner.",
                file=f,
            )
        np.savetxt(f, solid.points, fmt="v %.17g %.17g %.17g")
        np.savetxt(f, faces + 1, fmt="f %d %d %d %d")


def _design_loop(
    run,
    mesh,
    base,
    protected,
    control,
    loads_at,
    *,
    repeat=None,
    seed=None,
    excitation=None,
    void=None,
):
    opt = control.optimizer(base, protected, void)
    reference = opt.cut(~opt.void) if opt.void.any() else None
    full_solid = reference.solid if reference else base
    seed_cut = None
    if seed is not None:
        root = Path(seed)
        if json.loads((root / "status.json").read_text())["status"] != "complete":
            raise ValueError("seed must come from a completed design")
        with np.load(root / "evolution.npz", allow_pickle=False) as prev:
            if (
                not np.array_equal(prev["points"], mesh.points)
                or not np.array_equal(prev["cells"], mesh.cells)
                or not np.array_equal(prev["protected"], protected)
                or not np.array_equal(prev.get("void", np.zeros_like(opt.void)), opt.void)
            ):
                raise ValueError("seed and new design envelope differ")
            opt.seed(prev["density"][-1])
        run.metadata["seed_sha256"] = sha256(root / "evolution.npz")
        # A fractional-only seed remains usable. Compare physical cuts only
        # when the previous design also saved the compact solid.
        if (root / "binary.npz").is_file():
            with np.load(root / "binary.npz", allow_pickle=False) as old:
                ids = old["cell_ids"]
                if (
                    ids.ndim != 1
                    or ids.dtype.kind not in "iu"
                    or not len(ids)
                    or ids.min() < 0
                    or ids.max() >= len(mesh.cells)
                    or len(np.unique(ids)) != len(ids)
                    or not np.array_equal(old["node_ids"][old["cells"]], mesh.cells[ids])
                ):
                    raise ValueError("seed cut does not match design envelope")
                seed_cut = np.zeros(len(mesh.cells), dtype=bool)
                seed_cut[ids] = True
                if (seed_cut & opt.void).any() or np.any(~seed_cut & protected):
                    raise ValueError("seed cut violates mandatory walls or voids")
            run.metadata["seed_binary_sha256"] = sha256(root / "binary.npz")
    run.metadata.update(
        material=material_summary(base),
        initial_mass_kg=full_solid.mass,
        permanent_void_cells=int(opt.void.sum()),
        protected_cells=int(protected.sum()),
        cell_count=len(mesh.cells),
        objective="mean static compliance for sampled nodal load vectors",
        **opt.budget.mass_record(protected),
    )
    if excitation is not None:
        run.metadata["objective"] = (
            "squared vertical quarter-chord tip amplitude under a fixed harmonic load"
        )
        np.savez_compressed(
            run.path / "harmonic-input.npz",
            load_N=excitation.load,
            probe=excitation.probe,
            frequency_Hz=excitation.frequency,
            rayleigh_s=excitation.beta,
            dt_s=excitation.dt,
            displaced_density_kg_m3=excitation.displaced_density,
        )
    densities, trace = [], []
    baseline = None
    for iteration in range(control.iterations + 1):
        densities.append(opt.density)
        loads, info = loads_at(opt)
        weights = np.ones(len(loads)) / len(loads)
        if baseline is None:
            baseline = loads.copy()
        if iteration == control.iterations:
            break
        if excitation is None:
            rec = opt.step(loads, weights)
        else:
            # Keep the static comparisons on precisely the same basis for
            # both objectives. Only the proposed density change is different.
            rec = opt.evaluate(loads, weights)
            rec.update(excitation.step(opt))
        current_cases = rec.pop("load_compliances")
        if iteration == 0:
            if not np.isfinite(rec["compliance"]) or rec["compliance"] <= 0:
                raise ValueError("initial loads must produce positive finite compliance")
            initial_cases = current_cases.copy()
        rec.update(info)
        run.record(rec)
        trace.append(rec)
    # Check both the final loading and the original loading on the final design.
    end = opt.evaluate(loads, weights)
    same_load = opt.evaluate(baseline)
    fixed_compliance = same_load["compliance"] / len(baseline)
    continuous = opt.model()
    field = int(np.argmax(end["load_compliances"]))
    u = continuous.static(loads[field])
    fields = continuous.fields(u)
    write_vtu(
        run.path / "density.vtu",
        continuous,
        u,
        force=loads[field],
        computed=fields,
        cell_data={"density_fraction": opt.density, "protected": protected},
    )
    d = np.array(densities)
    np.savez_compressed(
        run.path / "evolution.npz",
        points=mesh.points,
        cells=mesh.cells,
        density=d,
        protected=protected,
        void=opt.void,
        volume=base.volumes,
        energy_density=fields.energy_density,
        u=u,
        peak_von_mises=fields.peak_von_mises,
        baseline=baseline,
        final_loads=loads,
        **({"cell_mass_kg": opt.budget.weights} if opt.budget.is_mass else {}),
    )
    summary = dict(
        initial_case_compliance_J=initial_cases,
        initial_compliance_J=trace[0]["compliance"],
        final_case_compliance_J=end["load_compliances"],
        final_case_under_initial_loads_J=same_load["load_compliances"],
        fractional_field_case_zero_based=field,
        final_compliance_J=end["compliance"],
        final_under_initial_loads_J=fixed_compliance,
        initial_load_reduction=1 - fixed_compliance / trace[0]["compliance"],
        volume_fraction=end["volume_fraction"],
        mass_kg=end["mass"],
        added_m3=sum(r["added_volume"] for r in trace),
        removed_m3=sum(r["removed_volume"] for r in trace),
        max_change_last=trace[-1]["max_change"],
        regrown_cells=int(
            np.count_nonzero(np.any((np.minimum.accumulate(d, axis=0) < 0.2) & (d > 0.5), axis=0))
        ),
        final_loading=info,
    )
    # Use the unoptimized physical specimen with sealed volumes intact.
    original_loads = reference.restrict(loads) if reference else loads
    full = [float((f * full_solid.static(f)).sum()) for f in original_loads]
    summary.update(
        full_mass_kg=full_solid.mass,
        full_compliance_J=float(np.mean(full)),
        full_case_compliance_J=full,
    )
    binary, threshold, bridges = _binary(opt)
    binary, surface = manifold.project(opt, binary, bridges, boundary=control.boundary)
    compact = binary.solid
    if opt.budget.is_mass:
        summary.update(
            **opt.budget.summary(protected, opt.density, binary),
            added_mass_kg=sum(r["added_mass_kg"] for r in trace),
            removed_mass_kg=sum(r["removed_mass_kg"] for r in trace),
        )
    if excitation is not None:
        original = excitation.restrict(reference) if reference else excitation
        full_response, full_defect, _ = original.solve(full_solid)
        cut_response, cut_defect, _ = excitation.restrict(binary).solve(compact)
        summary["harmonic"] = dict(
            frequency_Hz=excitation.frequency,
            full_tip_m=abs(full_response),
            full_relative_residual=full_defect,
            initial_fractional_tip_m=trace[0]["harmonic_tip_m"],
            final_fractional_tip_m=trace[-1]["harmonic_next_tip_m"],
            cut_tip_m=abs(cut_response),
            cut_relative_residual=cut_defect,
            distinct_updates=sum(r["max_change"] > 0 for r in trace),
            total_trials=sum(r["harmonic_trials"] for r in trace),
        )
    fb = binary.restrict(loads)
    cm = []
    energy = np.empty((len(fb), len(binary.cells)))
    peak = np.empty_like(energy)
    j = 0
    largest = -1.0
    for i, f in enumerate(fb):
        displacement = compact.static(f)
        cm.append(float((f * displacement).sum()))
        magnitude = np.linalg.norm(displacement, axis=1)
        node = int(np.argmax(magnitude))
        if magnitude[node] > largest:
            largest, largest_case, largest_node = float(magnitude[node]), i, int(binary.nodes[node])
        state = compact.fields(displacement)
        energy[i] = state.energy_density
        peak[i] = state.peak_von_mises
        if i == 0 or cm[i] > cm[j]:
            j, ub, worst = i, displacement, state
    reserved = protected[binary.cells]
    write_vtu(
        run.path / "binary.vtu",
        compact,
        ub,
        force=fb[j],
        computed=worst,
        cell_data={
            "original_cell": binary.cells,
            "bridge": np.isin(binary.cells, bridges),
            "protected": reserved,
        },
    )
    np.savez_compressed(
        run.path / "binary.npz",
        node_ids=binary.nodes,
        cell_ids=binary.cells,
        **material_arrays(compact),
        points=compact.points,
        cells=compact.cells,
        protected=reserved,
        volume=compact.volumes,
        displacement=ub,
        loads=fb,
        energy_density_by_case=energy,
        peak_von_mises_by_case=peak,
        peak_von_mises=peak[j],
        fixed=compact.fixed,
    )
    _obj(run.path / "binary.obj", compact, surface["after"])
    input_cm = [float((f * compact.static(f)).sum()) for f in binary.restrict(baseline)]
    summary.update(
        binary_surface=surface,
        binary_cutoff=threshold,
        binary_bridge_ids=bridges,
        binary_cells=len(binary.cells),
        dropped_cells=len(binary.dropped),
        binary_mass_kg=compact.mass,
        binary_volume_fraction=compact.volumes.sum() / base.volumes.sum(),
        binary_compliance_J=float(np.mean(cm)),
        binary_case_compliance_J=cm,
        binary_field_case_zero_based=j,
        binary_case_under_initial_loads_J=input_cm,
        binary_under_initial_loads_J=float(np.mean(input_cm)),
        binary_field_max_displacement_m=float(np.linalg.norm(ub, axis=1).max()),
        binary_max_displacement_m=largest,
        binary_max_displacement_case_zero_based=largest_case,
        binary_max_displacement_node_id=largest_node,
    )
    if seed_cut is not None:
        retained = np.zeros_like(seed_cut)
        retained[binary.cells] = True
        added = np.flatnonzero(retained & ~seed_cut)
        removed = np.flatnonzero(seed_cut & ~retained)
        summary["binary_change_from_seed"] = dict(
            added_cell_ids=added,
            removed_cell_ids=removed,
            added_m3=base.volumes[added].sum(),
            removed_m3=base.volumes[removed].sum(),
        )
        if opt.budget.is_mass:
            summary["binary_change_from_seed"].update(
                added_mass_kg=opt.budget.weights[added].sum(),
                removed_mass_kg=opt.budget.weights[removed].sum(),
            )
    if repeat is not None:
        summary["binary_fsi"] = repeat(compact_mesh(mesh, binary.nodes, binary.cells), compact)
    return summary


def bracket_design(run, *, size_m, shape, material, forces_N, design, seed=None):
    """Three-dimensional cantilever design with a distributed central end load."""
    mesh = block(size_m, shape)
    fixed = mesh.nodes("x-")
    solid = Solid(mesh.points, mesh.cells, get_material(material), fixed)
    i, j, k = np.indices(shape)
    # Protect clamped cells and a small loading pad centred at the other end.
    pad = (
        (i == shape[0] - 1)
        & (np.abs(2 * j + 1 - shape[1]) <= 1)
        & (np.abs(2 * k + 1 - shape[2]) <= 1)
    )
    protected = ((i == 0) | pad).ravel()
    loaded = np.unique(mesh.cells[pad.ravel()][:, [1, 2, 5, 6]])
    forces = np.asarray(forces_N, dtype=float)
    if forces.ndim != 2 or forces.shape[1] != 3 or not len(forces):
        raise ValueError("one or more three-component force vectors required")
    loads = np.zeros((len(forces), len(mesh.points), 3))
    loads[:, loaded] = forces[:, None, :] / len(loaded)
    return _design_loop(
        run, mesh, solid, protected, DesignControls(**design), lambda _: (loads, {}), seed=seed
    )


def sleeve_design(run, *, tube_case, design, samples, seed=None):
    """Re-solve both fluid domains on every design, including the compact binary."""
    c = TubeCase(**tube_case)
    mesh = tube(c.inner_m, c.outer_m, c.length_m, c.shape)
    base = Solid(mesh.points, mesh.cells, get_material(c.material), tube_supports(mesh))
    i, j, k = np.indices(c.shape)
    wet = (i == 0) | (i == c.shape[0] - 1)
    caps = (k == 0) | (k == c.shape[2] - 1)
    if type(samples) is not int or not 2 <= samples <= c.steps:
        raise ValueError("invalid number of load samples")

    def load_cycle(opt):
        f, info = tube_solve(c, mesh, opt.model(), collect_loads=samples)
        return f, info

    def replay(compact, solid):
        _, metrics = tube_solve(c, compact, solid)
        return metrics

    return _design_loop(
        run,
        mesh,
        base,
        (wet | caps).ravel(),
        DesignControls(**design),
        load_cycle,
        repeat=replay,
        seed=seed,
    )


def saved_wing_loads(c, mesh, source, first_step):
    """Lift validated compact equilibrium loads to the full reference nodes.

    Historical edge/corner contacts may provide loads for a subsequent repair,
    but the source must always have one face-connected body and all wet walls.
    """
    from .wing_cut import validate_cut

    status = json.loads((source / "status.json").read_text())
    samples = status.get("samples")
    if (
        status.get("status") != "complete"
        or type(samples) is not int
        or not 0 <= samples <= c.steps
    ):
        raise ValueError("expected a completed wing history with a valid step count")
    with np.load(source / "fields.npz", allow_pickle=False) as data:
        if not {"node_ids", "cell_ids", "points", "cells", "force", "step"} <= set(data.files):
            raise ValueError("incomplete wing snapshot archive")
        nodes, cells = data["node_ids"], data["cell_ids"]
        cut = validate_cut(c, mesh, nodes, cells, boundary="audit")
        x, conn = data["points"], data["cells"]
        if (
            x.dtype.kind not in "fiu"
            or conn.dtype.kind not in "iu"
            or not np.array_equal(x, cut.points)
            or not np.array_equal(conn, cut.cells)
        ):
            raise ValueError("saved wing mesh does not match design envelope")
        steps = data["step"]
        if (
            steps.ndim != 1
            or steps.dtype.kind not in "iu"
            or not len(steps)
            or steps[0] < 1
            or steps[-1] > c.steps
            or np.any(steps[1:] <= steps[:-1])
        ):
            raise ValueError("invalid or unordered wing snapshot steps")
        # A force-only static archive may have no integrated history. A
        # completed solver trajectory must match its exact accepted clock.
        if samples:
            meta = json.loads((source / "metadata.json").read_text())
            restart = meta.get("restart_step", 0)
            expected = np.linspace(
                c.steps - samples + 1, c.steps, min(samples, c.snapshots), dtype=int
            )
            if (
                type(restart) is not int
                or restart != c.steps - samples
                or not np.array_equal(steps, np.union1d(expected, [c.steps]))
            ):
                raise ValueError("stored snapshots disagree with the accepted wing clock")
        elif "u" in data:
            raise ValueError("wing motion recorded with zero accepted steps")
        force = data["force"]
        if (
            force.dtype.kind not in "iuf"
            or force.shape != (len(steps), len(nodes), 3)
            or not np.isfinite(force).all()
        ):
            raise ValueError("invalid force snapshots for the compact wing mesh")
        selected = steps >= first_step
        if not selected.any():
            raise ValueError("no snapshot at or after the requested step")
        loads = np.zeros((selected.sum(), *mesh.points.shape))
        loads[:, nodes] = force[selected]
        active = np.zeros(len(mesh.cells), bool)
        active[cells] = True
        return loads, active, nodes, steps[selected]


def wing_design(
    run,
    source,
    *,
    design,
    first_step=None,
    seed=None,
    response_Hz=None,
    spars=(),
    ribs=(),
    include_global_peak=False,
):
    """Design the interior with actual loads sampled from a completed LES run."""
    source = Path(source)
    case = json.loads((source / "case.json").read_text())
    if (
        case.pop("kind") != "wing"
        or json.loads((source / "status.json").read_text())["status"] != "complete"
    ):
        raise ValueError("supply a completed wing simulation")
    c = WingCase(**case)
    if c.mount is not None:
        raise ValueError("the wing design objective assumes a clamped root")
    if first_step is None:
        first_step = 1 + c.steps // 2
    if type(first_step) is not int or first_step < 0:
        raise ValueError("first_step must be a nonnegative integer")
    mesh = c.structural_geometry
    base = clamped_wing(c, mesh)
    from .peak_load import augment

    batch = saved_wing_loads(c, mesh, source, first_step)
    samples, _, ids, sample_steps = batch
    loads, steps, peak = augment(c, mesh, source, batch, include_global_peak)
    if peak is not None:
        run.metadata.update(global_peak=peak, snapshot_steps=sample_steps)
    run.metadata.update(
        steps=steps,
        case=case,
        load_sha256=sha256(source / "fields.npz"),
        static_load_basis="end equilibrium",
    )
    excitation = None
    if response_Hz is not None:
        from .harmonic_design import from_source

        excitation, fit = from_source(
            c, mesh, source, samples, sample_steps, ids, first_step, response_Hz
        )
        run.metadata["harmonic_fit"] = fit
    void, wall = pockets.masks(c)
    result = _design_loop(
        run,
        mesh,
        base,
        retained(mesh.shape, spars, ribs) | wall,
        DesignControls(**design),
        lambda _: (loads, {}),
        seed=seed,
        excitation=excitation,
        void=void,
    )
    return result
