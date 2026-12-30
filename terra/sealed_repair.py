"""Full-density post exchanges on a wing with sealed internal flows.

The search uses paired, complete archives of simultaneous structural loads.
The cellwise stress envelope identifies one additional simultaneous state,
never a synthetic field assembled from unrelated instants.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from . import enclosed, manifold, pockets
from .cavity import _boundary, wet_surface
from .envelope import load_envelope
from .harmonic_design import tip_measurement
from .layup import material_summary
from .output import Run, save_json, sha256
from .panel_audit import _case, _frames, _model, _unit_load
from .profile import sharp_skin
from .solid import Newmark
from .solid_hex import von_mises
from .stress_design import _change, _evaluate, _export, _seed, _solve
from .wing import WingCase, build_wing
from .wing_clearance import WingClearance, retained
from .wing_cut import archived_cut, validate_topology


@dataclass(frozen=True)
class Controls:
    pressure_Pa: float = 2100.0
    min_gap: float = 0.95
    max_increase: float = 0.03
    span_radius: int = 2
    finalists: int = 8

    def __post_init__(self):
        if (
            any(
                type(x) not in (int, float)
                for x in (self.pressure_Pa, self.min_gap, self.max_increase)
            )
            or not 0 < self.pressure_Pa < np.inf
            or not 0 < self.min_gap <= 1
            or not 0 <= self.max_increase < 1
            or type(self.span_radius) is not int
            or self.span_radius < 0
            or type(self.finalists) is not int
            or self.finalists < 1
        ):
            raise ValueError("invalid pressure, gap, response limit or search size")


@dataclass
class History:
    steps: np.ndarray
    loads: np.ndarray
    saved: np.ndarray
    tip: np.ndarray
    record: dict


def _json(path):
    return json.loads(path.read_text())


def _regions(folder, data, model, c, full, steps, f):
    """Check clock, spatial support and sum of the three independent reactions."""
    total = data["force_outer"]
    if (
        total.dtype.kind != "f"
        or total.shape != f.shape
        or np.any(total[:, np.setdiff1d(np.arange(f.shape[1]), model.exterior)])
    ):
        raise ValueError("invalid exterior force field")
    for p in c.pockets:
        box = p.element_ids(c.shape)
        faces = np.searchsorted(model.mesh.node_ids, _boundary(full.cells[box])[:, [0, 3, 2, 1]])
        surface = enclosed.skin(model.mesh.points, faces)
        wet = surface.ids
        with np.load(folder / f"pocket-{p.name}.npz", allow_pickle=False) as chamber:
            force = chamber["force"]
            if (
                not np.array_equal(steps, chamber["step"])
                or not np.array_equal(wet[surface.triangles], chamber["wall_triangles"])
                or force.dtype.kind != "f"
                or force.shape != f.shape
                or np.any(force[:, np.setdiff1d(np.arange(f.shape[1]), wet)])
            ):
                raise ValueError(f"inconsistent {p.name} chamber loads")
            total += force
    if not np.allclose(total, f, atol=1e-15, rtol=1e-12):
        raise ValueError("exterior and chamber loads do not reconstruct total force")


def _history(folder, c, full, expected=None):
    config, status = _case(folder, "wing")
    if (
        WingCase(**config) != c
        or status.get("samples") != c.steps
        or not c.track_extrema
        or c.modes
        or c.displaced_mass
        or c.root_pulse is not None
        or not c.pockets
        or not all(p.filled and p.lattice is not None for p in c.pockets)
        or not 0 < c.ramp_steps < c.steps
    ):
        raise ValueError("need matching complete full-space viscous sealed-wing histories")
    critical = _json(folder / "summary.json")["envelope"]
    with np.load(folder / "fields.npz", allow_pickle=False) as data:
        model = _model(c, full, data)
        validate_topology(model.mesh.cells)
        if expected is not None and not np.array_equal(model.mesh.cell_ids, expected):
            raise ValueError("history cell IDs do not match the specified physical cut")
        steps, u, f = _frames(data, c, status["samples"], model.mesh.points.shape)
        _regions(folder, data, model, c, full, steps, f)
        a = load_envelope(folder, data, critical)
    t, g, x = int(a["critical_step"]), a["critical_force"], a["critical_u"]
    if (
        any(
            v.shape != u.shape[1:] or v.dtype.kind != "f" or not np.isfinite(v).all()
            for v in (x, g)
        )
        or not np.array_equal(x, a["critical_u_elastic"])
        or np.any(x[model.solid.fixed])
        or np.any(u[:, model.solid.fixed])
        or np.any(g[model._inside])
        or np.any(f[:, model._inside])
    ):
        raise ValueError("invalid force or displacement in recorded wing history")
    for motion in u:
        model.guard(motion)
    model.guard(x)
    vm = von_mises(model.solid.gauss(x)[1])
    if (
        not np.allclose(vm.max(axis=1), a["critical_peak_von_mises"], atol=1e-8, rtol=1e-10)
        or not np.isclose(vm.max(), critical["peak_stress_Pa"], rtol=1e-10, atol=1e-8)
        or not np.isclose(
            vm[int(a["critical_cell"]), int(a["critical_gauss"])], vm.max(), rtol=1e-10, atol=1e-8
        )
    ):
        raise ValueError("recorded displacement does not reproduce the critical stress")
    all_steps = np.union1d(steps, t)
    saved = np.isin(all_steps, steps)
    if t in steps:
        k = int(np.searchsorted(steps, t))
        if not np.array_equal(f[k], g) or not np.array_equal(u[k], x):
            raise ValueError("critical state disagrees with corresponding snapshot")
    loads = np.zeros((len(all_steps), *full.points.shape))
    nodes = model.mesh.node_ids
    loads[np.flatnonzero(saved)[:, None], nodes] = f
    loads[np.searchsorted(all_steps, t), nodes] = g
    tip = np.einsum("tij,ij->t", u, tip_measurement(c, model.mesh))
    record = dict(
        snapshots=len(steps),
        critical=critical,
        fields_sha256=sha256(folder / "fields.npz"),
        envelope_sha256=sha256(folder / "envelope.npz"),
        case_sha256=sha256(folder / "case.json"),
    )
    return History(all_steps, loads, saved, tip, record)


def _training(c, histories, pressure, *, neighbours=3):
    frames, times = [], []
    for h in histories:
        t = h.record["critical"]["stress_step"]
        nearest = np.argsort(abs(h.steps - t), kind="stable")[:neighbours]
        late = np.flatnonzero(h.saved & (h.steps > c.ramp_steps))
        if not len(late):
            raise ValueError("need post-ramp force snapshots")
        pick = np.union1d(
            nearest, late[np.linspace(0, len(late) - 1, min(4, len(late)), dtype=int)]
        )
        frames.append(h.loads[pick])
        times.append(h.steps[pick])
    return np.concatenate([*frames, pressure[None]]), np.concatenate([*times, [0]])


def _trial(c, full, opt, mask, training, *, split=False):
    cut = opt.cut(mask)
    if cut.dropped.size:
        raise ValueError("post exchange would leave debris")
    loads, steps = training
    r = _evaluate(c, full, cut, loads, steps)
    peak = r.stress[:-1].max(axis=0)
    item = dict(
        peak_Pa=peak.max(),
        hot=tuple(map(int, np.unravel_index(cut.cells[peak.argmax()], full.shape)[:2])),
        pressure_peak_Pa=r.stress[-1].max(),
        gap=r.summary["min_separation_ratio"],
        post_compliance_J=r.compliance[steps > c.ramp_steps].mean(),
        mass_kg=cut.solid.mass,
    )
    if split:
        i, j, _ = np.unravel_index(cut.cells, full.shape)
        aft = np.where(i > 5, peak, -np.inf)
        item.update(fore_Pa=peak[i < 5].max(), aft_Pa=aft.max(), aft_station=int(j[aft.argmax()]))
    return item


def _proposals(full, opt, initial, current, hot, controls, *, first):
    """Open one donor stack or two adjacent ones, then spend leftover volume."""
    shape = full.shape
    active = current.reshape(shape)
    locked = opt.solid.reshape(shape)
    avoid = opt.void.reshape(shape).any(axis=2)
    donors = (active & ~locked).any(axis=2)
    if first:
        groups = []
        for i, j in np.argwhere(donors):
            groups.append([(i, j)])
            if i + 1 < shape[0] and donors[i + 1, j]:
                groups.append([(i, j), (i + 1, j)])
    else:
        groups = [[]]
    usable = ~active.all(axis=2) & ~avoid
    # Never fill a column that was just donated.
    usable &= ~(initial.reshape(shape) & ~active).any(axis=2)
    i0, j0 = hot
    targets = [
        (i, j)
        for i, j in np.argwhere(usable)
        if abs(i - i0) <= shape[0] // 2 and abs(j - j0) <= controls.span_radius
    ]
    volume = opt.base.volumes
    mass = volume * opt.base._rho
    for group in groups:
        for target in targets:
            if target in group:
                continue
            mk = active.copy()
            for donor in group:
                mk[donor] = locked[donor]
            mk[target] = True
            flat = mk.ravel()
            if (
                volume @ flat > (volume @ initial) * (1 + 1e-12)
                or mass @ flat > (mass @ initial) * (1 + 1e-12)
                or label(mk)[1] != 1
                or not manifold.inspect(full.cells[flat])["manifold"]
            ):
                continue
            yield flat


def _rank(rows):
    """Within 1% of the least stress prefer the lowest post-ramp compliance."""
    pending = list(rows)
    while pending:
        best = min(r["peak_Pa"] for r in pending)
        near = [r for r in pending if r["peak_Pa"] <= best * 1.01]
        yield from sorted(
            near, key=lambda r: (r["post_compliance_J"], r["pressure_peak_Pa"], r["mass_kg"])
        )
        pending = [r for r in pending if r["peak_Pa"] > best * 1.01]


def _fore(initial, protected, count):
    """A local family specific to trial 3 of the two-chamber brace example."""
    if initial.shape != (12, 16, 6) or count not in (6, 7):
        raise ValueError("the layer search needs the two-chamber example and 6 or 7 front cells")
    expected = protected.copy()
    expected[1:5, 1] = expected[6, 1] = expected[2, 12] = True
    expected[1, 12, 4] = True
    if not np.array_equal(expected, initial):
        raise ValueError("layer template needs the original three-spar seed")
    common = initial.copy()
    common[1:5, 1, 2:4] = False
    common[1, 1, 4] = False
    if count == 7:
        common[1, 1, 1] = False
    common[1, 12, 4] = False
    common[6, 3, 1] = True
    common[7, 12] = True
    # Place a full post and two skin reinforcements at distinct stations.
    for post, liners in permutations(range(11, 15), 2):
        mk = common.copy()
        mk[1, post] = True
        mk[1, liners, [1, 4]] = True
        if count == 6:
            yield mk
        else:
            for j, k in np.argwhere(~mk[1, 11:15]):
                candidate = mk.copy()
                candidate[1, 11 + j, k] = True
                yield candidate


def _aft(front, center):
    """Enumerate a pair at the skins, a central pair and one bridging cell."""
    for a, b, d in product(
        range(center - 3, center), range(center - 1, center + 2), range(center + 1, center + 4)
    ):
        if not 0 < a < b < d < front.shape[1] - 1:
            continue
        for k in range(1, 5):
            mk = front.copy()
            mk[9, a, [1, 4]] = True
            mk[9, b, [2, 3]] = True
            mk[9, d, k] = True
            yield mk


def _layers(c, full, opt, initial, training, controls, count, target):
    """Rank template positions by exact direct solves before the all-frame checks."""
    if full.shape != (12, 16, 6) or controls.span_radius != Controls.span_radius:
        raise ValueError("layer templates need the example mesh and fixed span neighborhoods")
    locked = retained(full.shape, (5, 8, 10)) | pockets.masks(c)[1]
    if not np.array_equal(locked, opt.solid) or tuple(p.cells for p in c.pockets) != (
        ((2, 3, 2), (5, 10, 4)),
        ((6, 5, 2), (8, 11, 4)),
    ):
        raise ValueError("layer templates require the example chambers and spars 5, 8, 10")
    volume = opt.base.volumes
    mass = volume * opt.base._rho
    coordinate = full.points[full.cells, 1].mean(axis=1) / c.span_m
    start = _trial(c, full, opt, initial, training, split=True)
    rows = [dict(start, trial=0, parent=None)]
    states = [initial]
    parent = 0
    for stage in ("fore", "aft"):
        current = states[parent].reshape(full.shape)
        options = (
            _fore(current, locked.reshape(full.shape), count)
            if stage == "fore"
            else _aft(current, rows[parent]["aft_station"])
        )
        feasible = []
        for mk in options:
            flat = mk.ravel()
            if (
                volume @ flat > (volume @ initial) * (1 + 1e-12)
                or mass @ flat > (mass @ initial) * (1 + 1e-12)
                or np.any(locked & ~flat)
                or np.any(opt.void & flat)
                or label(mk)[1] != 1
                or not manifold.inspect(full.cells[flat])["manifold"]
            ):
                continue
            result = _trial(c, full, opt, flat, training, split=True)
            ok = (
                result["peak_Pa"] < rows[parent]["peak_Pa"]
                and result["gap"] >= controls.min_gap
                and result["pressure_peak_Pa"] <= start["pressure_peak_Pa"]
                and result["post_compliance_J"]
                <= start["post_compliance_J"] * (1 + controls.max_increase)
                and (count == 6 or result["fore_Pa"] <= target)
            )
            result.update(
                trial=len(rows),
                parent=parent,
                stage=stage,
                passed=bool(ok),
                span_weighted_mass_kg=(mass * coordinate**3) @ flat,
                change=_change(states[parent], flat, volume),
            )
            rows.append(result)
            states.append(flat)
            if ok:
                feasible.append(result)
        if stage == "fore":
            if not feasible:
                raise ValueError("no feasible forward layer template")
            key = "fore_Pa" if count == 6 else "span_weighted_mass_kg"
            parent = min(feasible, key=lambda r: (r[key], r["fore_Pa"]))["trial"]
    return rows, states


def _search(c, full, opt, initial, training, controls):
    start = _trial(c, full, opt, initial, training)
    rows = [dict(start, trial=0, parent=None)]
    states = [initial]
    seen = {initial.tobytes()}
    parents = rows.copy()
    for depth in (1, 2):
        good = []
        for parent in parents:
            mk = states[parent["trial"]]
            for new in _proposals(
                full, opt, initial, mk, parent["hot"], controls, first=depth == 1
            ):
                if new.tobytes() in seen:
                    continue
                seen.add(new.tobytes())
                item = _trial(c, full, opt, new, training)
                item.update(
                    trial=len(rows),
                    parent=parent["trial"],
                    change=_change(mk, new, opt.base.volumes),
                )
                rows.append(item)
                states.append(new)
                item["passed"] = bool(
                    item["gap"] >= controls.min_gap
                    and item["pressure_peak_Pa"] <= start["pressure_peak_Pa"]
                    and item["peak_Pa"] < parent["peak_Pa"]
                    and item["post_compliance_J"]
                    <= start["post_compliance_J"] * (1 + controls.max_increase)
                )
                if item["passed"]:
                    good.append(item)
        parents = list(_rank(good))[: controls.finalists]
    return rows, states


def _response(c, full, cut, h):
    r = _evaluate(c, full, cut, h.loads, h.steps)
    tip = np.einsum("tij,ij->t", r.u, cut.restrict(tip_measurement(c, full)))
    k = int(np.argmax(r.stress.max(axis=1)))
    j = int(np.argmax(r.stress[k]))
    summary = dict(
        r.summary,
        stress_gauss=int(von_mises(cut.solid.gauss(r.u[k])[1][j]).argmax()),
        saved_peak_Pa=r.stress[h.saved].max(),
        critical_load_peak_Pa=r.stress[h.steps == h.record["critical"]["stress_step"]].max(),
        post_compliance_J=r.compliance[h.saved & (h.steps > c.ramp_steps)].mean(),
        peak_static_tip_m=abs(tip).max(),
    )
    return summary, r


def _pressure(c, full, cut, pressure):
    # A single independent load. The dummy time only satisfies the generic
    # evaluator's late-window averaging and never appears in the report.
    r = _evaluate(c, full, cut, pressure[None], np.array([c.steps]))
    return dict(
        peak_Pa=r.stress.max(),
        cell_id=r.summary["stress_cell_id"],
        gap=r.summary["min_separation_ratio"],
    )


def _passes(a, b, controls):
    return (
        b["min_separation_ratio"] >= controls.min_gap
        and b["peak_stress_Pa"] < a["peak_stress_Pa"]
        and all(
            b[key] <= a[key] * (1 + controls.max_increase)
            for key in ("post_compliance_J", "peak_static_tip_m")
        )
    )


def _screens(c, full, cut, histories):
    return [_response(c, full, cut, h)[0] for h in histories]


def run_search(baseline, seed, source, out, controls=Controls(), *, checks=(), layers=None):
    """Produce a native wing-design run. No fluid solver or mutable seed required."""
    baseline, seed, source = map(Path, (baseline, seed, source))
    inputs, _ = _case(source, "wing")
    config, _ = _case(seed, "wing-design")
    c = WingCase(**inputs)
    full = c.structural_geometry
    design_hash = sha256(seed / "binary.npz")
    if _json(source / "metadata.json").get("design_sha256") != design_hash or _json(
        seed / "metadata.json"
    ).get("load_sha256") != sha256(baseline / "fields.npz"):
        raise ValueError("archives do not form a baseline-to-design-to-replay chain")
    with np.load(seed / "binary.npz", allow_pickle=False) as data:
        mesh = archived_cut(c, full, seed, data)
        validate_topology(mesh.cells)
    opt, initial, density = _seed(seed, c, full, config)
    histories = [
        _history(baseline, c, full, np.flatnonzero(~opt.void)),
        _history(source, c, full, mesh.cell_ids),
    ]
    pressure = controls.pressure_Pa * _unit_load(sharp_skin(full, c))
    if layers is not None and (type(layers) is not int or layers not in (6, 7)):
        raise ValueError("use 6 or 7 front cells for the layer templates")
    training = _training(c, histories, pressure, neighbours=4 if layers else 3)
    case = dict(config, kind="wing-design", sealed_repair=asdict(controls))
    if layers:
        case["sealed_repair"]["layers"] = layers
    with Run(out, case) as run:
        if layers:
            rows, states = _layers(
                c,
                full,
                opt,
                initial,
                training,
                controls,
                layers,
                histories[0].record["critical"]["peak_stress_Pa"],
            )
            ranked = sorted(
                (r for r in rows if r.get("passed") and r["stage"] == "aft"),
                key=lambda r: (r["aft_Pa"], r["peak_Pa"]),
            )
        else:
            rows, states = _search(c, full, opt, initial, training, controls)
            ranked = list(_rank(r for r in rows if r.get("passed")))
        audit = dict(training_steps=training[1][:-1], trials=rows)
        save_json(run.path / "search.json", audit)
        original = opt.cut(initial)
        before = _screens(c, full, original, histories)
        nominal = _pressure(c, full, original, pressure)
        del original
        for winner in ranked[: controls.finalists]:
            chosen = states[winner["trial"]]
            cut = opt.cut(chosen)
            after = _screens(c, full, cut, histories)
            if all(_passes(a, b, controls) for a, b in zip(before, after)):
                break
        else:
            raise ValueError("no improved post exchange passed the full primary checks")
        check_reports = []
        seen = {h.record["fields_sha256"] for h in histories}
        for folder in map(Path, checks):
            h = _history(folder, c, full)
            if h.record["fields_sha256"] in seen:
                raise ValueError("additional checks must use independent archives")
            seen.add(h.record["fields_sha256"])
            a = _response(c, full, opt.cut(initial), h)[0]
            b = _response(c, full, cut, h)[0]
            if not _passes(a, b, controls):
                raise ValueError("selected cut failed an independent archived-load check")
            check_reports.append(dict(source=h.record, seed=a, cut=b))
            del h
        final_pressure = _pressure(c, full, cut, pressure)
        if (
            final_pressure["gap"] < controls.min_gap
            or final_pressure["peak_Pa"] > nominal["peak_Pa"]
        ):
            raise ValueError("selected cut failed the uniform pressure test")
        validate_topology(cut.solid.cells)
        pockets.validate_cut(c, cut.cells)
        if cut.dropped.size or not np.array_equal(cut.cells, np.flatnonzero(chosen)):
            raise ValueError("inconsistent selected cut")
        selected = winner["trial"]
        ids = [selected]
        while ids[0]:
            ids.insert(0, rows[ids[0]]["parent"])
        trace = [states[i] for i in ids]
        h = histories[1]
        run.metadata.update(
            case=inputs,
            steps=h.steps,
            material=material_summary(opt.base),
            load_sha256=h.record["fields_sha256"],
            seed_binary_sha256=design_hash,
            seed_sha256=sha256(seed / "evolution.npz"),
            protected_cells=int(opt.solid.sum()),
            objective="minimize peak stress with full-density post exchanges under frozen loads",
        )
        opt.seed(density)
        start, _ = _solve(full, opt.model(), h.loads)
        compliance = [
            float(np.einsum("tij,tij->", start, h.loads) / len(h.steps)),
            before[1]["mean_compliance_J"],
        ]
        del start
        for mk in trace[1:-1]:
            compliance.append(_response(c, full, opt.cut(mk), h)[0]["mean_compliance_J"])
        _, r = _response(c, full, cut, h)
        summary = _export(run, full, opt, trace, h.loads, r, cut, density, compliance)
        study = dict(
            controls=case["sealed_repair"],
            trial_count=len(rows) - 1,
            selected_path=ids,
            seed_binary_sha256=design_hash,
            cut_binary_sha256=sha256(run.path / "binary.npz"),
            protected_cells=opt.solid.sum(),
            void_cells=opt.void.sum(),
            initial_mass_kg=rows[0]["mass_kg"],
            final_mass_kg=cut.solid.mass,
            change=summary["binary_change_from_seed"],
            volume_fraction=summary["volume_fraction"],
            histories=[
                dict(source=x.record, seed=a, cut=b) for x, a, b in zip(histories, before, after)
            ],
            checks=check_reports,
            pressure=dict(seed=nominal, cut=final_pressure),
        )
        summary.update(
            moves=len(ids) - 1,
            study=study,
            binary_surface=dict(
                policy="require",
                before=manifold.inspect(full.cells[initial]),
                after=manifold.inspect(cut.solid.cells),
            ),
        )
        save_json(run.path / "summary.json", summary)
    return study


def _transient(c, mesh, surface, solid, h, frequency, count):
    """Forced replay, excluding the extra point at the source stress maximum."""
    samples = h.steps[h.saved]
    force = h.loads[h.saved]
    if np.any(force[:, np.setdiff1d(np.arange(force.shape[1]), mesh.node_ids)]):
        raise ValueError("lost a loaded node in transient replay")
    loads = force[:, mesh.node_ids]
    measure = tip_measurement(c, mesh)
    dt = c.steps * c.dt / count
    beta = c.zeta_first / (np.pi * frequency)
    dyn = Newmark(solid, dt, beta=beta)
    guard = WingClearance(mesh, surface)
    previous = loads[0]
    state = dyn.initial(force=previous)
    clock = np.linspace(0, c.steps, count + 1)
    tip = np.zeros_like(clock)
    peak = net = work = error = 0.0
    gap = 1.0
    for i, t in enumerate(clock[1:], 1):
        k = max(1, int(np.searchsorted(samples, t)))
        fraction = max(0.0, (t - samples[k - 1]) / (samples[k] - samples[k - 1]))
        current = loads[k - 1] + fraction * (loads[k] - loads[k - 1])
        trial = dyn.trial(state, current)
        du = (trial.u - state.u).ravel()
        supplied = 0.5 * (previous + current).ravel() @ du
        net += supplied - beta / dt * (du @ (solid.K @ du))
        work += abs(supplied)
        error = max(error, abs(sum(dyn.energy(trial)) - net))
        gap = min(gap, guard(trial.u))
        peak = max(peak, von_mises(solid.gauss(trial.u)[1]).max())
        tip[i] = np.sum(measure * trial.u)
        previous, state = current, trial
    if not np.isfinite(error) or error > 1e-6 * work or not work > 0:
        raise ValueError("inconsistent Newmark work in frozen replay")
    return dict(
        intervals=count,
        dt_s=dt,
        peak_tip_m=abs(tip).max(),
        late_tip_std_m=tip[count // 2 :].std(),
        peak_Pa=peak,
        min_gap=gap,
        max_energy_error_over_absolute_work=error / work,
    ), np.interp(samples, clock, tip)


def motion(source, seed, design):
    """Attach a tip-motion check at two independent structural time increments."""
    source, seed, design = map(Path, (source, seed, design))
    inputs, _ = _case(source, "wing")
    _case(design, "wing-design")
    _case(seed, "wing-design")
    c = WingCase(**inputs)
    study = _json(design / "summary.json")["study"]
    if (
        sha256(seed / "binary.npz") != study["seed_binary_sha256"]
        or sha256(design / "binary.npz") != study["cut_binary_sha256"]
        or _json(source / "metadata.json").get("design_sha256") != study["seed_binary_sha256"]
    ):
        raise ValueError("motion study design provenance mismatch")
    h = _history(source, c, c.structural_geometry)
    if (
        study["histories"][1]["source"] != h.record
        or h.saved.sum() < 3
        or not np.linalg.norm(h.tip) > 0
    ):
        raise ValueError("motion study requires the original nonzero displacement history")
    out = {"source_peak_saved_tip_m": abs(h.tip).max()}
    for name, folder in [("seed", seed), ("cut", design)]:
        mesh, surface, solid = build_wing(c, folder)
        validate_topology(mesh.cells)
        freq = solid.modes(1)[0][0]
        responses = []
        for ratio in (2, 4):
            row, tip = _transient(
                c, mesh, surface, solid, h, freq, ratio * (int(h.saved.sum()) - 1)
            )
            if name == "seed":
                row["relative_tip_error_at_saved_times"] = np.linalg.norm(
                    tip - h.tip
                ) / np.linalg.norm(h.tip)
            responses.append(row)
        out[name] = dict(first_Hz=freq, transient=responses)
        del mesh, surface, solid
    return dict(study, motion=out)


def pressure_box(c, design, pressure_Pa):
    """Independent signs of uniform pressure, optionally including all dry voids."""
    if (
        type(pressure_Pa) not in (float, int)
        or not 0 < pressure_Pa < np.inf
        or not c.pockets
        or not all(p.filled for p in c.pockets)
    ):
        raise ValueError("positive pressure and a wing with chambers required")
    full = c.structural_geometry
    mesh, surface, solid = build_wing(c, design)
    validate_topology(mesh.cells)
    present = np.zeros(len(full.cells), bool)
    present[mesh.cell_ids] = True
    groups, n = label((~present & ~pockets.masks(c)[0]).reshape(full.shape))
    if n + len(c.pockets) + 1 > 10:
        raise ValueError("pressure corner audit limited to ten independent regions")
    ids = np.arange(len(full.cells)).reshape(full.shape)
    regions = [p.element_ids(c.shape) for p in c.pockets]
    wet_count = 1 + len(regions)
    names = ["outer", *(p.name for p in c.pockets), *(f"dry_{i}" for i in range(1, n + 1))]
    regions.extend(ids[groups == i] for i in range(1, n + 1))
    loads = [pressure_Pa * _unit_load(surface)]
    for region, cells in enumerate(regions):
        original = _boundary(full.cells[cells])[:, [0, 3, 2, 1]]
        faces = np.searchsorted(mesh.node_ids, original)
        if np.any(faces >= len(mesh.points)) or not np.array_equal(mesh.node_ids[faces], original):
            raise ValueError("missing solid node on a cavity wall")
        if region < len(c.pockets) and c.pockets[region].lattice is None:
            # Match the 2 x 2 quadrature of a declared acoustic cavity.
            wall = wet_surface(mesh.points, faces)
            loads.append(wall.distribute(-pressure_Pa * wall.area[:, None] * wall.normal))
        else:
            wall = enclosed.skin(mesh.points, faces)
            loads.append(wall.distribute(enclosed.reactions(wall, pressure_Pa)))
    loads = np.stack(loads)
    if np.linalg.norm(loads.sum(axis=1)) > 1e-10 * np.linalg.norm(loads):
        raise ValueError("nonzero pressure resultant on a closed surface")
    u, residual = _solve(mesh, solid, loads)
    guard = WingClearance(mesh, surface)
    slopes = [guard.ratios(x) - 1 for x in u]
    if guard.map is not None:
        extra = [np.einsum("ij,ij->i", guard.map @ x, guard.profile_direction) for x in u]
        slopes = np.hstack((slopes, extra))
    stress = np.stack([solid.gauss(x)[1].ravel() for x in u])

    def worst(count):
        high = low = None
        for signs in product((-1, 1), repeat=count):
            gap = 1 + np.min(signs @ np.asarray(slopes)[:count])
            vm = von_mises((signs @ stress[:count]).reshape(-1, 8, 6))
            if high is None or vm.max() > high["peak_Pa"]:
                i, j = np.unravel_index(vm.argmax(), vm.shape)
                high = dict(peak_Pa=vm[i, j], cell_id=mesh.cell_ids[i], gauss=j, peak_signs=signs)
            if low is None or gap < low["gap"]:
                low = dict(gap=gap, gap_signs=signs)
        return dict(corners=2**count, **high, **low)

    return dict(
        pressure_Pa=pressure_Pa,
        names=names,
        topology=manifold.inspect(mesh.cells),
        dry_void_sizes=np.bincount(groups.ravel())[1:],
        max_relative_residual=residual,
        filled_walls=worst(wet_count),
        including_dry_voids=worst(len(loads)),
    )


def compare(source, seed, pairs):
    """Bundle matching search and motion reports and stress-test their physical cuts."""
    source, seed = map(Path, (source, seed))
    c = WingCase(**_case(source, "wing")[0])
    seed_hash = sha256(seed / "binary.npz")
    source_hash = sha256(source / "fields.npz")
    if _json(source / "metadata.json").get("design_sha256") != seed_hash:
        raise ValueError("wrong seed for pressure comparison")
    studies = {}
    paths = dict(original=None, seed=seed)
    for design, report in pairs:
        design = Path(design)
        _case(design, "wing-design")
        study = _json(Path(report))
        if (
            study["seed_binary_sha256"] != seed_hash
            or study["cut_binary_sha256"] != sha256(design / "binary.npz")
            or study["histories"][1]["source"]["fields_sha256"] != source_hash
            or "motion" not in study
            or {k: v for k, v in study.items() if k != "motion"}
            != _json(design / "summary.json")["study"]
        ):
            raise ValueError("mismatched search and motion reports")
        name = str(study["controls"].get("layers", "posts"))
        if name in studies:
            raise ValueError("duplicate repair type")
        studies[name] = study
        paths[name] = design
    if "posts" not in studies:
        raise ValueError("supply the original whole-post study")
    first = studies.pop("posts")
    pressure = first["controls"]["pressure_Pa"]
    if any(d["controls"]["pressure_Pa"] != pressure for d in studies.values()):
        raise ValueError("pressure levels differ")
    return dict(
        first,
        layer_options=studies,
        pressure_sweep={name: pressure_box(c, path, pressure) for name, path in paths.items()},
    )
