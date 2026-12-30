"""Free response of a 3-D wing under changes to the resolved wall and LES closure.

Compare six physical models on the same build. Optionally add a diagnostic
in which a single structure experiences the mean force on several grids.
The shifted grids all receive the very same converged motion at each step.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.sweep import sample
from terra.wing import WingCase
from tools.free_wing import AFTER, integrate, mechanics, rms
from tools.grid_phase import close, history, read_json
from tools.impulse_wing import cases
from tools.load_spectrum import late_signals
from tools.phase_wing import quadrature

WALLS = ("roma", "bao5", "sharp")
MODELS = (*WALLS, *(w + "-wale" for w in WALLS))


def variant(base, model):
    if model not in MODELS:
        raise ValueError("unrecognized wall and subgrid choice")
    cfg = base.copy()
    if not model.startswith("sharp"):
        cfg.pop("wall")
        cfg.pop("outer_time_scheme")
        cfg["displaced_mass"] = True
    if model.startswith("bao5"):
        cfg["marker_kernel"] = "bao5"
    if model.endswith("-wale"):
        cfg.update(cs=0.0, sgs="wale", cw=0.5)
    return cfg


def matrix(levels, speeds, models=MODELS, *, members=(), phase_at=()):
    """Return name, original input, count. Zero means an ordinary coupled run."""
    selected = {tuple(x) for x in phase_at}
    if selected and (
        not members
        or not set(models).intersection(("sharp", "roma"))
        or not selected <= {(n, u) for n in levels for u in speeds}
    ):
        raise ValueError("select phase controls and members within the requested matrix")
    for _, pair in cases(levels, speeds):
        base = pair["endpoint"][1]
        key = f"{base['speed_m_s']:g}-{base['cells_per_chord']}"
        for model in models:
            cfg = variant(base, model)
            yield f"wallmix-{key}-{model}", cfg, 0
            if model in ("sharp", "roma") and (
                not selected or (base["cells_per_chord"], base["speed_m_s"]) in selected
            ):
                for count in members:
                    quadrature(count)
                    yield f"phase-flex-{key}-{model}-{count}", dict(cfg, checkpoint_every=0), count


def generate(folder, inputs):
    folder.mkdir(parents=True, exist_ok=False)
    for name, cfg, count in inputs:
        for label, options in [
            (name, cfg),
            ("pilot-" + name, dict(cfg, steps=100, snapshots=2, checkpoint_every=0)),
        ]:
            dest = folder / (label + ".json")
            if dest.exists():
                raise ValueError("duplicate generated configuration")
            save_json(dest, options)
            if count:
                print(f"python -m tools.phase_wing '{dest}' --members {count} --out runs/{label}")
            else:
                print(f"terra run '{dest}' --out runs/{label}")


def check_settings(meta, c, count):
    offsets = quadrature(count or 1)
    configs = meta["flow_configs"] if count else [meta["astra"]]
    expected = [replace(c, offset_dx=dz).flow_options for dz in offsets]
    if json.loads(json.dumps(expected)) != configs or meta.get("restart_step", 0) != 0:
        raise ValueError("unexpected fluid models, grid origins or starting state")
    if count and meta["physical_force_atol_N"] != c.controls["force_atol"]:
        raise ValueError("inconsistent tolerance per unit grid weight")
    if not count:
        actual = meta["effective_mass_kg"]
        physical = meta["structural_mass_kg"]
        if c.wall == "sharp":
            close(actual, physical, "unadjusted mass")
        elif not 0 < actual < physical:
            raise ValueError("missing displaced fluid correction")
    close(meta["total_dry_mass_kg"], meta["rig"]["mass_kg"], "total dry mass")


def check_average(c, x, count, frames, after=AFTER):
    """Check every aggregate and the transpose transfer in independently saved frames."""
    t = x["time_s"]
    start = int(np.searchsorted(t, after))
    if start >= len(t):
        raise ValueError("no post-pulse samples")
    sl = slice(start, None)
    groups = {}
    spread = {}
    for suffix, key in [
        ("CL", "CL"),
        ("Qh_J", "generalized_plunge_J"),
        ("Qa_Nm", "generalized_pitch_Nm"),
    ]:
        a = np.stack([x[f"grid_{j}_{suffix}"] for j in range(count)], axis=1)
        close(a.mean(axis=1), x[key], key + " averaged over all origins")
        groups[suffix] = a
        spread[suffix] = dict(
            time_mean=a[sl].mean(axis=0),
            rms_disagreement=rms(a[sl] - x[key][sl, None]),
            rms_aggregate=rms(x[key][sl]),
        )
    # Each grid is evaluated on the common trajectory. Individual work
    # contributions need not have the same sign or even the same scale.
    work = {}
    for force, q, ref in [
        ("Qh_J", 2 * x["plunge_m"] / c.chord_m, "plunge_work_J"),
        ("Qa_Nm", np.deg2rad(x["pitch_deg"]), "pitch_work_J"),
    ]:
        w = np.stack([integrate(q, column) for column in groups[force].T], axis=1)
        close(w.mean(axis=1), x[ref], "grid-averaged " + ref)
        work[ref] = w[sl].sum(axis=0)
    step = frames["step"]
    close(step, np.linspace(1, c.steps, c.snapshots, dtype=int), "frame clocks")
    points = frames["points"]
    close(points, c.structural_geometry.points, "structural grid")
    force = frames["grid_force"]
    if force.shape != (len(step), count, *points.shape):
        raise ValueError("incorrect grid forces")
    close(force.mean(axis=1), frames["force"], "mean nodal force")
    scale = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.span_m * c.chord_m
    z = force[:, :, :, 2].sum(axis=-1)
    moment = np.cross(points - [c.mount["x_ea"] * c.chord_m, 0.0, 0.0], force).sum(axis=2)
    close(z / scale, groups["CL"][step - 1], "nodal lift")
    close(-z * c.chord_m / 2, groups["Qh_J"][step - 1], "nodal plunge")
    close(moment[:, :, 1], groups["Qa_Nm"][step - 1], "nodal pitch")
    return dict(steps=len(t), frames=len(step), spread=spread, grid_work=work)


def read_record(path, cfg, count, identifiers):
    expected = dict(cfg)
    if count:
        expected["grid_origins_dx"] = quadrature(count).tolist()
    if read_json(path / "case.json") != expected:
        raise ValueError("changed wing or solver settings in " + path.name)
    opts = cfg.copy()
    opts.pop("kind")
    c = WingCase(**opts)
    state = read_json(path / "status.json")
    if state["status"] == "failed":
        # Retain ASTRA's velocity/density guard separately from an unconverged
        # nonlinear iteration. No rates are computed on a shortened history.
        accepted = state["samples"]
        error = state.get("error", "")
        coupling = state.get("exception") == "ConvergenceError" and bool(error)
        guard = (
            state.get("exception") == "RuntimeError"
            and "outside low-Mach limits" in error
            and error.startswith(
                (
                    "LES predictor ",
                    "WALE predictor ",
                    "immersed correction ",
                    "WALE wall velocity ",
                    "sharp-wall step ",
                )
            )
        )
        if not (type(accepted) is int and 0 <= accepted < c.steps and (guard or coupling)):
            raise ValueError("need a recorded coupling or fluid failure in " + path.name)
        row = dict(
            status="failed",
            settings=expected,
            accepted=accepted,
            reason="fluid guard" if guard else "coupling",
            error=error,
            status_sha256=sha256(path / "status.json"),
        )
        if guard:
            meta = read_json(path / "metadata.json")
            check_settings(meta, c, count)
            for key in ("source_sha256", "astra_sha256", "rig"):
                if not meta[key] or identifiers.setdefault(key, meta[key]) != meta[key]:
                    raise ValueError("different builds or supports at " + path.name)
            row["metadata_sha256"] = sha256(path / "metadata.json")
            if accepted:
                prefix, digest = history(path, accepted, c.dt)
                if np.max(prefix["ratio"]) > 1:
                    raise ValueError("unconverged prefix")
                row.update(
                    history_sha256=digest,
                    last_s=prefix["time_s"][-1],
                    max_ratio=np.max(prefix["ratio"]),
                    peak_pitch_deg=np.max(np.abs(prefix["pitch_deg"])),
                )
        return row
    if state["status"] != "complete" or state["samples"] != c.steps:
        raise ValueError("unfinished " + path.name)
    meta = read_json(path / "metadata.json")
    check_settings(meta, c, count)
    for key in ["astra_sha256", "source_sha256", "rig", *(["driver_sha256"] if count else [])]:
        if not meta[key] or identifiers.setdefault(key, meta[key]) != meta[key]:
            raise ValueError("different builds or supports at " + path.name)
    x, digest = history(path, c.steps, c.dt)
    s = read_json(path / "summary.json")
    close(x["ratio"].max(), s["max_ratio"], "maximum coupling ratio")
    close(abs(x["energy_error_J"]).max(), s["max_energy_error_J"], "energy residual")
    normalizer = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.chord_m * c.span_m
    for key, force in [("CL", "lift_N"), ("CD", "drag_N")]:
        close(normalizer * x[key], x[force], key + " units")
    row = dict(
        status="complete",
        settings=expected,
        history_sha256=digest,
        metadata_sha256=sha256(path / "metadata.json"),
        summary_sha256=sha256(path / "summary.json"),
        **mechanics(x, c, AFTER),
    )
    if count:
        frames = path / "samples.npz"
        if sha256(frames) != s["samples_sha256"] or len(s["sampled_fluid_peaks"]) != count:
            raise ValueError("missing or modified offset record")
        with np.load(frames, allow_pickle=False) as a:
            row["offsets"] = check_average(c, x, count, a)
        peaks = s["sampled_fluid_peaks"]
    else:
        peaks = [s]
    row["peaks"] = {
        k: max(g[k] for g in peaks)
        for k in ("max_lattice_mach", "peak_density_departure", "max_sgs_ratio")
    }
    w = x["time_s"] >= AFTER
    row["mean_CD"] = np.mean(x["CD"][w])
    row["rms_CL"] = rms(x["CL"][w])
    if "slip_rms_m_s" in x:
        row["slip_rms_m_s"] = rms(x["slip_rms_m_s"][w])
    fit = sample(path, c, AFTER)
    close(fit["peak_coupling_ratio"], s["max_ratio"], "peak convergence")
    row["fit"] = fit
    row["spectra"] = late_signals(x, c.dt)
    return row


def report(root, inputs):
    rows = {}
    identifiers = {}
    for name, cfg, count in inputs:
        if name in rows:
            raise ValueError("duplicate comparison")
        rows[name] = read_record(root / name, cfg, count, identifiers)
    if not rows or not identifiers:
        raise ValueError("need at least one completed control")
    return dict(after_s=AFTER, common=identifiers, runs=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--generate", type=Path)
    action.add_argument("--runs", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--levels", nargs="+", type=int, default=[16, 24])
    ap.add_argument("--speeds", nargs="+", type=int, default=[6, 9])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--members", nargs="+", type=int, default=[])
    ap.add_argument(
        "--phase-at",
        nargs=2,
        type=int,
        action="append",
        default=[],
        metavar=("CELLS", "SPEED"),
        help="restrict multi-grid controls to this setting (repeatable)",
    )
    args = ap.parse_args()
    data = matrix(
        args.levels, args.speeds, args.models, members=args.members, phase_at=args.phase_at
    )
    if args.generate:
        if args.out:
            ap.error("use --generate alone to write inputs")
        generate(args.generate, data)
        return
    if not args.out or args.out.exists():
        ap.error("choose a new --out for the report")
    save_json(args.out, report(args.runs, data))


if __name__ == "__main__":
    main()
