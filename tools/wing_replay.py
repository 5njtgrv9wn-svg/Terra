"""Prepare matched sharp-wing simulations or audit completed coupled runs."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

import numpy as np

from terra.harmonic_design import tip_measurement
from terra.layup import clamped_wing
from terra.mesh import compact_mesh
from terra.output import save_json, sha256
from terra.solid_hex import strain_mode, von_mises
from terra.wing import WingCase
from terra.wing_clearance import WingClearance, retained
from terra.wing_cut import validate_topology
from tools import replay_events
from tools.evolution_audit import read
from tools.vibration_study import motion

TEMPLATE = Path(__file__).resolve().parents[1] / "cases/wing-sharp.json"
DEFAULT_DESIGNS = ("solid", "harmonic", "harmonic-final", "compliance")
DESIGNS = {
    "solid": (None, "wing-sharp"),
    "harmonic": ("web-harmonic-design/design-001", "web-harmonic-design/flow-001"),
    "harmonic-final": ("web-harmonic-design/design-003", "web-harmonic-design/flow-003"),
    "compliance": ("web-braced-design/design-003", "web-braced-design/flow-003"),
    "stress": ("stress-design", None),
    "clean-harmonic": ("manifold-harmonic", None),
    "clean-stress": ("manifold-stress", None),
}
MODES = (10, 32, 0)
LEVELS = (16, 24)


def case(level, modes, *, pilot=False):
    """Keep physical duration, ramp, gust and wake cadence fixed on refinement."""
    if level not in LEVELS or modes not in MODES:
        raise ValueError("choose 16/24 cells per chord and 10/32/0 modes")
    config = json.loads(TEMPLATE.read_text())
    for name in ("steps", "ramp_steps", "wake_interval"):
        config[name] = round(config[name] * level / config["cells_per_chord"])
    config.update(cells_per_chord=level, modes=modes)
    if pilot:
        config.update(steps=6 * level, snapshots=3, checkpoint_every=0)
    return config


def _tag(level, count):
    basis = f"m{count}" if count else "full"
    return f"n{level}-{basis}"


def _requests(levels, modes, designs):
    for values, available in ((levels, LEVELS), (modes, MODES), (designs, DESIGNS)):
        if not values or len(set(values)) != len(values) or not set(values) <= set(available):
            raise ValueError("choose distinct levels, modes and designs")
    return [(n, m, d) for n in levels for m in modes for d in designs]


def _run(root, level, count, name):
    """Prefer an explicitly named replay to a matching historical reference."""
    path = root / f"replay-{name}-{_tag(level, count)}"
    prior = DESIGNS[name][1]
    if prior and (level, count) == (16, 10) and not path.exists() and (root / prior).exists():
        return root / prior
    return path


def generate(
    out, *, levels=(16,), modes=MODES, designs=DEFAULT_DESIGNS, runs="runs", retries=False
):
    """Write unique pilot and production inputs. Return commands without executing them."""
    out, runs = Path(out), Path(runs)
    requests = _requests(levels, modes, designs)
    out.mkdir(parents=True, exist_ok=False)
    lines = []
    for n, m, name in requests:
        tag = _tag(n, m)
        path = _run(runs, n, m, name)
        folder = DESIGNS[name][0]
        design = ["--design", str(runs / folder)] if folder else []
        if retries:
            if not (path / "status.json").is_file():
                lines.append(f"# Missing strict trajectory: {path}")
                continue
            command = replay_events.prepare(out, runs, path, case(n, m), design)
            if command:
                lines.append(command)
            continue
        for pilot in (True, False):
            prefix = "pilot-" if pilot else ""
            cfg = out / f"{prefix}{tag}.json"
            if not cfg.exists():
                save_json(cfg, case(n, m, pilot=pilot))
            target = runs / f"pilot-replay-{name}-{tag}" if pilot else path
            if path.exists() or target.exists():
                if not pilot or not path.exists():
                    lines.append(f"# Existing directory to verify: {target}")
                continue
            command = ["terra", "run", str(cfg), *design, "--out", str(target)]
            lines.append(shlex.join(command))
    return lines


def _geometry(root, name, full):
    folder = DESIGNS[name][0]
    if not folder:
        mesh = compact_mesh(full, np.arange(len(full.points)), np.arange(len(full.cells)))
        return mesh, None
    design = root / folder
    cfg = read(design, "case")
    if read(design, "status")["status"] != "complete" or cfg["kind"] != "wing-design":
        raise ValueError(f"incomplete physical design in {design}")
    path = design / "binary.npz"
    with np.load(path, allow_pickle=False) as d:
        mesh = compact_mesh(full, d["node_ids"], d["cell_ids"])
        fixed = np.zeros(mesh.points.shape, bool)
        fixed[mesh.nodes("root")] = True
        keep = retained(full.shape, cfg.get("spars", ()), cfg.get("ribs", ()))
        if not (
            np.array_equal(mesh.cells, d["cells"])
            and np.array_equal(mesh.points, d["points"])
            and np.array_equal(fixed, d["fixed"])
            and np.isin(np.flatnonzero(keep), mesh.cell_ids).all()
        ):
            raise ValueError("design geometry, clamp or protected webs disagree")
    # The original named comparisons predate the boundary setting. Audit
    # those records with a warning, while requiring regular repaired cuts.
    historical = (
        not name.startswith("clean-") and cfg.get("design", {}).get("boundary", "audit") == "audit"
    )
    validate_topology(mesh.cells, audit=historical)
    return mesh, sha256(path)


def _history(path, c, cut, summary):
    names = ["iterations", "tip_z_m", "CL", "lift_N", "upper_p_Pa", "inlet_p_Pa"]
    if cut:
        names.append("min_separation_ratio")
    with (path / "history.csv").open() as stream:
        keys = stream.readline().strip().split(",")
        if cut and "min_separation_ratio" not in keys:
            raise ValueError("a cut wing requires a positive separation check at every step")
        rows = np.loadtxt(stream, delimiter=",", usecols=[keys.index(k) for k in names], ndmin=2)
    h = dict(zip(names, rows.T))
    count = h["iterations"]
    scale = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.span_m * c.chord_m
    if (
        len(keys) != len(set(keys))
        or rows.shape != (c.steps, len(names))
        or not np.isfinite(rows).all()
        or not (count == np.floor(count)).all()
        or count.min() < 1
        or count.max() != summary["max_iterations"]
        or not np.allclose(h["CL"] * scale, h["lift_N"], rtol=1e-11, atol=1e-13)
    ):
        raise ValueError("invalid iteration or force history")
    return h, scale


def _equilibrium(solid, modes, beta, arrays):
    """Check the *solved* space, and report the independent nodal imbalance."""
    u, v, a, f = (x.reshape(len(x), -1).T for x in arrays)
    if any(np.any(x[solid.fixed.ravel()]) for x in (u, v, a)):
        raise ValueError("root motion violates the clamp")
    r = solid.M @ a + solid.K @ (u + beta * v) - f
    free = solid.free
    load = np.linalg.norm(f[free])
    if load <= 0:
        raise ValueError("missing nodal excitation")
    nodal = np.linalg.norm(r[free]) / load
    solved = nodal
    if modes is not None:
        phi = modes.reshape(len(modes), -1)
        projected = np.linalg.norm(phi @ f)
        mass_phi = solid.M @ phi.T
        if projected <= 0 or not np.allclose(
            phi @ mass_phi, np.eye(len(phi)), atol=1e-7, rtol=1e-7
        ):
            raise ValueError("invalid modal basis or generalized load")
        for x in (u, v, a):
            if np.linalg.norm(x - phi.T @ (mass_phi.T @ x)) > 1e-7 * np.linalg.norm(x):
                raise ValueError("sampled state lies outside the declared modal subspace")
        solved = np.linalg.norm(phi @ r) / projected
    if not np.isfinite([solved, nodal]).all() or solved > 1e-5:
        raise ValueError("sampled forces and states violate structural equilibrium")
    return dict(solved_space_residual=solved, free_dof_residual=nodal)


def _fields(path, c, mesh, meta, h):
    solid = clamped_wing(c, mesh)
    with np.load(path / "modes.npz", allow_pickle=False) as modes:
        freq, phi = modes["frequency"], modes["shapes"]
    # A full-space wing still records one mode to set the Rayleigh coefficient.
    count = max(1, c.modes)
    if not (
        freq.shape == (count,)
        and phi.shape == (count, *mesh.points.shape)
        and np.isfinite(phi).all()
        and np.isfinite(freq).all()
        and np.all(freq > 0)
        and np.all(np.diff(freq) >= 0)
        and np.array_equal(freq, meta["frequencies_Hz"])
        and np.isclose(freq[0], meta["dry_clamped_first_Hz"])
        and np.isclose(c.zeta_first / (np.pi * freq[0]), meta["rayleigh_s"], atol=1e-15)
        and np.isclose(solid.mass, meta["structural_mass_kg"], rtol=1e-10, atol=0)
    ):
        raise ValueError("modal data, mass or damping disagree")
    steps = np.linspace(1, c.steps, c.snapshots, dtype=int)
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        for key in ("cell_ids", "node_ids", "cells", "points"):
            field = data[key]
            if (key != "points" and field.dtype.kind not in "iu") or not np.array_equal(
                field, getattr(mesh, key)
            ):
                raise ValueError(f"replay disagrees with design {key}")
        arrays = [data[k] for k in ("u", "v", "a", "force")]
        peak = data["peak_von_mises"]
        if (
            data["step"].dtype.kind not in "iu"
            or not np.array_equal(steps, data["step"])
            or peak.shape != (len(steps), len(mesh.cells))
            or peak.dtype.kind != "f"
            or not np.isfinite(peak).all()
            or np.any(peak < 0)
            or any(
                x.shape != (len(steps), *mesh.points.shape)
                or x.dtype.kind != "f"
                or not np.isfinite(x).all()
                for x in arrays
            )
        ):
            raise ValueError("invalid step or field dimensions")
    u, _, _, f = arrays
    inside = np.ones(len(mesh.points), dtype=bool)
    inside[mesh.nodes()] = False
    if np.any(f[:, inside]):
        raise ValueError("interior node carries an exterior wing load")
    tip = np.einsum("tij,ij->t", u, tip_measurement(c, mesh))
    guard = WingClearance(mesh)
    gaps = np.array([guard(x) for x in u])
    stress = np.stack([von_mises(solid.gauss(x)[1]).max(axis=1) for x in u])
    if not (
        np.allclose(tip, h["tip_z_m"][steps - 1], atol=1e-13, rtol=1e-10)
        and np.allclose(f[:, :, 2].sum(1), h["lift_N"][steps - 1], atol=1e-13, rtol=1e-10)
        and np.allclose(stress, peak, rtol=1e-9, atol=1e-7)
        and (
            "min_separation_ratio" not in h
            or np.allclose(gaps, h["min_separation_ratio"][steps - 1], rtol=1e-11, atol=0)
        )
    ):
        raise ValueError("stress, clearance, tip or lift disagrees with saved fields")
    result = _equilibrium(solid, phi if c.modes else None, meta["rayleigh_s"], arrays)
    result.update(
        free_dofs=len(solid.free),
        field_samples=len(steps),
        sampled_min_separation_ratio=gaps.min(),
        sampled_min_separation_step=int(steps[gaps.argmin()]),
    )
    for name, window in (("ramp", steps <= c.ramp_steps), ("late", steps > c.steps // 2)):
        i, j = np.unravel_index(peak[window].argmax(), peak[window].shape)
        result[name] = dict(
            peak_stress_Pa=peak[window][i, j],
            stress_cell_id=int(mesh.cell_ids[j]),
            stress_step=int(steps[window][i]),
        )
    return result


def _measure(path, config, mesh, digest):
    values = dict(config)
    values.pop("kind")
    c = WingCase(**values)
    if read(path, "status")["status"] != "complete" or read(path, "case") != config:
        raise ValueError(f"expected a complete matching coupled run in {path}")
    meta, summary = read(path, "metadata"), read(path, "summary")
    if meta.get("design_sha256") != digest:
        raise ValueError(f"design binary SHA mismatch in {path}")
    if (
        meta["restart_step"] != 0
        or meta["astra"] != json.loads(json.dumps(c.flow_options))
        or meta["cells"] != len(mesh.cells)
        or meta["mechanics"] != "linear"
        or strain_mode(meta["enhanced_strain"])
        != (True if c.enhanced_strain is None else c.enhanced_strain)
    ):
        raise ValueError(f"wrong initial state, flow or structural operator in {path}")
    h, area_load = _history(path, c, digest is not None, summary)
    fields = _fields(path, c, mesh, meta, h)
    result, _ = motion(path, config)
    result.update(fields)
    if not (
        np.isclose(result["peak_ratio"], summary["max_ratio"])
        and np.isclose(
            result["peak_energy_error_J"], summary["max_energy_error_J"], rtol=1e-8, atol=1e-16
        )
    ):
        raise ValueError("inconsistent coupling diagnostics")
    result.update(
        design_sha256=digest,
        cells_per_chord=c.cells_per_chord,
        modes=c.modes,
        dt_s=c.dt,
        accepted_steps=c.steps,
        stress_cell_ijk=list(map(int, np.unravel_index(result["stress_cell_id"], mesh.shape))),
        peak_iterations=summary["max_iterations"],
        mean_iterations=h["iterations"].mean(),
        peak_upper_pressure_Pa=h["upper_p_Pa"].max(),
        peak_inlet_pressure_Pa=h["inlet_p_Pa"].max(),
        mean_CL=h["CL"][c.steps // 2 :].mean(),
        amplitude_CL=result["lift_N"] / area_load,
        tip_per_CL_m=result["tip_m"] * area_load / result["lift_N"] if result["lift_N"] else None,
        peak_lattice_mach=summary["max_lattice_mach"],
        peak_density_departure=summary["peak_density_departure"],
    )
    result["sha256"].update(
        {k: sha256(path / k) for k in ("metadata.json", "case.json", "modes.npz")}
    )
    return result, meta["astra_sha256"]


def _comparison(row, reference):
    """Signed change relative to the explicitly named reference."""

    def percent(a, b):
        return 100 * (a / b - 1) if b else None

    result = {
        k + "_percent": percent(row[k], reference[k])
        for k in ("peak_stress_Pa", "tip_m", "peak_tip_m", "amplitude_CL")
    }
    for window in ("ramp", "late"):
        result[window + "_stress_percent"] = percent(
            row[window]["peak_stress_Pa"], reference[window]["peak_stress_Pa"]
        )
    key = (
        "min_separation_ratio" if "min_separation_ratio" in row else "sampled_min_separation_ratio"
    )
    result["separation_change"] = row[key] - reference[key]
    result["mean_CL_change"] = row["mean_CL"] - reference["mean_CL"]
    result["stress_cell_changed"] = row["stress_cell_id"] != reference["stress_cell_id"]
    for key in ("tip_phase_deg", "lift_phase_deg", "phase_tip_minus_lift_deg"):
        result[key + "_change"] = (row[key] - reference[key] + 180) % 360 - 180
    return result


def audit(root, *, levels=(16,), modes=MODES, designs=DEFAULT_DESIGNS, retries=False):
    """Require each requested measured run and compare only matched cases."""
    root = Path(root)
    requests = _requests(levels, modes, designs)
    base = case(16, 10)
    base.pop("kind")
    full = WingCase(**base).structural_geometry
    layouts = {name: _geometry(root, name, full) for name in designs}
    duplicates = [
        [a, b]
        for i, a in enumerate(designs)
        for b in designs[i + 1 :]
        if np.array_equal(layouts[a][0].cell_ids, layouts[b][0].cell_ids)
    ]
    results, modal, grid = {}, {}, {}
    engine = None
    for n, m, name in requests:
        path = _run(root, n, m, name)
        cfg = case(n, m)
        event = None
        if retries and read(path, "status")["status"] == "failed":
            original = path
            path = root / path.name.replace("replay-", "recovered-", 1)
            event = replay_events.audit(original, path, cfg)
            cfg["link_retry"] = True
        row, hashes = _measure(path, cfg, *layouts[name])
        if event is not None:
            row["recovery"] = event
        if not hashes or (engine is not None and hashes != engine):
            raise ValueError("inconsistent ASTRA source or build hashes across replays")
        engine = hashes
        row["path"] = str(path.relative_to(root))
        results[f"{name}-{_tag(n, m)}"] = row
    for n, m, name in requests:
        key = f"{name}-{_tag(n, m)}"
        if m and 0 in modes:
            modal[key] = _comparison(results[key], results[f"{name}-{_tag(n, 0)}"])
        if n == 24 and 16 in levels:
            grid[key] = _comparison(results[key], results[f"{name}-{_tag(16, m)}"])
    return dict(
        frequency_Hz=base["gust_frequency_Hz"],
        astra_sha256=engine,
        identical_cell_ids=duplicates,
        runs=results,
        modal_vs_full=modal,
        n24_vs_n16=grid,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, help="root of completed replays")
    p.add_argument("--out", required=True, type=Path, help="new input directory or audit JSON")
    p.add_argument("--levels", nargs="+", type=int, choices=LEVELS, default=[16])
    p.add_argument("--modes", nargs="+", type=int, choices=MODES, default=MODES)
    p.add_argument("--designs", nargs="+", choices=tuple(DESIGNS), default=DEFAULT_DESIGNS)
    p.add_argument("--runs", type=Path, default=Path("runs"), help="run root in printed commands")
    p.add_argument(
        "--retries",
        action="store_true",
        help="prepare or audit a separate bounded retry after an original rejected step",
    )
    args = p.parse_args(argv)
    selection = dict(
        levels=args.levels, modes=args.modes, designs=args.designs, retries=args.retries
    )
    try:
        if args.audit is not None:
            if args.out.exists():
                raise ValueError(f"output already exists: {args.out}")
            report = audit(args.audit, **selection)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_json(args.out, report)
            print(f"Audited {len(report['runs'])} coupled runs in {args.out}")
        else:
            print(*generate(args.out, runs=args.runs, **selection), sep="\n")
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
