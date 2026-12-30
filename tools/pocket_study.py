"""Audit independent chamber loads, exterior reactions and physical wing cuts."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from terra import enclosed, pockets
from terra.cavity import Cavity
from terra.envelope import load_envelope
from terra.output import numeric_history, save_json, sha256
from terra.wing import WingCase, build_wing
from tools.chamber_audit import sealed as audit_sealed
from tools.evolution_audit import audit as evolution
from tools.wing_replay import _equilibrium

BASE = Path(__file__).resolve().parents[1] / "cases" / "wing-pockets.json"


def cases():
    src = json.loads(BASE.read_text())
    yield "loaded", src
    for name, filled in (("passive", True), ("empty", False)):
        yield (
            name,
            dict(src, pockets=[dict(p, initial_Pa=0.0, filled=filled) for p in src["pockets"]]),
        )


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    for label, cfg in cases():
        save_json(root / f"pockets-{label}.json", cfg)
        save_json(root / f"pilot-pockets-{label}.json", dict(cfg, steps=32, snapshots=3))


def _near(a, b, message, atol=1e-14, rtol=1e-9):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=atol, rtol=rtol):
        raise ValueError(message)


def _chamber(r, path, h, data, initial):
    f = r.flow
    k = r.name + "_"
    ix = data["step"] - 1
    with np.load(path) as a:
        for name, x in (
            ("step", data["step"]),
            ("points", f.points),
            ("cells", f.cells),
            ("wet_faces", f.wet_faces),
            ("solid_faces", r.surface.faces),
        ):
            if not np.array_equal(a[name], x):
                raise ValueError("different internal mesh or time sampling")
        p, phi = a["pressure_Pa"], a["potential_m2_s"]
        forces = a["force"]
        marker = (f.B.T @ p.T).T.reshape(len(p), -1, 3)
        _near(forces, np.stack([r.surface.distribute(b) for b in marker]), "pressure transfer")
        _near(
            p @ np.asarray(f.M.sum(axis=1)).ravel() / f.volume,
            h[k + "mean_Pa"][ix],
            "mean pressure",
            1e-10,
        )
        _near(
            np.sum(p * (f.M @ p.T).T, axis=1) / (2 * f.bulk),
            h[k + "compression_J"][ix],
            "compression energy",
            1e-20,
        )
        _near(
            f.rho * np.sum(phi * (f.K @ phi.T).T, axis=1) / 2,
            h[k + "kinetic_J"][ix],
            "particle energy",
            1e-20,
        )
    volume = h[k + "volume_change_m3"] / f.volume
    error = np.abs((h[k + "mean_Pa"] - initial) / f.bulk + volume).max()
    _near(h[k + "work_J"] + h[k + "wall_J"], h[k + "transfer_defect_J"], "wall work sign", 1e-21)
    if error > 1e-10 or np.max(h[k + "ratio"]) > 1:
        raise ValueError("volume change or interface residual")
    return forces, dict(
        pressure_archive=sha256(path),
        volume_m3=f.volume,
        initial_Pa=initial,
        max_mean_Pa=h[k + "mean_Pa"].max(),
        min_mean_Pa=h[k + "mean_Pa"].min(),
        max_abs_dV_over_V=abs(volume).max(),
        max_volume_identity_error=error,
        max_local_pressure_Pa=h[k + "peak_Pa"].max(),
        max_mass_error_m3=abs(h[k + "mass_defect_m3"]).max(),
        max_transfer_error_J=abs(h[k + "transfer_defect_J"]).max(),
        net_work_J=h[k + "work_J"].sum(),
        max_resultant_N=h[k + "resultant_N"].max(),
        max_ratio=h[k + "ratio"].max(),
    )


def inspect(folder, expected, design=None):
    with ExitStack() as resources:
        return _inspect(folder, expected, design, resources)


def _inspect(folder, expected, design, resources):
    def read(key):
        return json.loads((folder / (key + ".json")).read_text())

    c = WingCase(**{k: v for k, v in expected.items() if k != "kind"})
    status, metadata, summary = map(read, ("status", "metadata", "summary"))
    if (
        read("case") != expected
        or status["status"] != "complete"
        or status["samples"] != c.steps
        or metadata["restart_step"]
        or c.modes
        or not c.track_extrema
        or metadata.get("design_sha256")
        != (None if design is None else sha256(design / "binary.npz"))
    ):
        raise ValueError("need an exact full-space run from rest with this physical cut")
    h = numeric_history(folder / "history.csv")
    if (
        not np.array_equal(h["step"], np.arange(1, c.steps + 1))
        or h["ratio"].max() > 1
        or not np.isfinite(h.view(float)).all()
        or h["min_separation_ratio"].min() <= 0
    ):
        raise ValueError("incomplete or unconverged time history")
    _near(h["time_s"], c.dt * h["step"], "clock")
    mesh, _, solid = build_wing(c, design)
    inner = pockets.regions(c, mesh, resources=resources)
    inputs = {p.name: p.initial_Pa for p in c.pockets}
    e0 = sum(r.flow.energy() for r in inner if isinstance(r.flow, Cavity))
    e = h["elastic_J"] + h["kinetic_J"]
    work = h["work_J"] if not inner else h["outer_work_J"]
    combined = work.copy()
    trace_keys = ["time_s", "tip_z_m", "lift_N", "cell_stress_Pa"]
    chambers = {}
    with np.load(folder / "fields.npz") as a:
        for key, values in (
            ("node_ids", mesh.node_ids),
            ("cell_ids", mesh.cell_ids),
            ("points", mesh.points),
            ("cells", mesh.cells),
        ):
            if not np.array_equal(a[key], values):
                raise ValueError("structure differs from original material layout")
        snapshots = np.linspace(1, c.steps, min(c.steps, c.snapshots), dtype=int)
        if not np.array_equal(a["step"], np.union1d(snapshots, [c.steps])):
            raise ValueError("missing saved frame")
        external = a["force_outer"] if inner else a["force"]
        total = external.copy()
        ids = a["step"] - 1
        for r in inner:
            name = r.name
            path = folder / f"pocket-{name}.npz"
            if isinstance(r.flow, enclosed.Enclosed):
                rule = metadata["pockets"][name].get("mass_rule", "reference")
                f, chambers[name] = audit_sealed(r, path, h, a, inputs[name], rule)
                # Work entering the solid + acoustic-fluid control volume.
                work = work + h[name + "_work_J"]
            else:
                f, chambers[name] = _chamber(r, path, h, a, inputs[name])
                e += h[name + "_kinetic_J"] + h[name + "_compression_J"]
            total += f
            trace_keys += [name + "_mean_Pa", name + "_volume_change_m3"]
            combined += h[name + "_work_J"]
        _near(total, a["force"], "force decomposition")
        _near(combined, h["work_J"], "work decomposition", 1e-19)
        _near(external.sum(axis=1)[:, 2], h["lift_N"][ids], "exterior contribution to lift")
        _near(external.sum(axis=1)[:, 0], h["drag_N"][ids], "exterior contribution to drag")
        eq = _equilibrium(
            solid, None, metadata["rayleigh_s"], [a[k] for k in ("u", "v", "a", "force")]
        )
        env = load_envelope(folder, a, summary["envelope"])
        if summary["envelope"]["peak_stress_Pa"] != h["cell_stress_Pa"].max():
            raise ValueError("peak envelope disagrees with stress history")
        mean = np.zeros(c.shape)
        mean.ravel()[mesh.cell_ids] = env["mean_density_J_m3"] * solid.volumes
        energy_fraction = mean.sum(axis=2) / mean.sum()
        layers = np.zeros(c.shape, bool)
        layers.ravel()[mesh.cell_ids] = True
    change = e - e0 - np.cumsum(work - h["damping_J"])
    _near(change, h["joint_defect_J" if inner else "energy_error_J"], "joint balance", 1e-16)
    scale = max(e.max(), e0, abs(np.cumsum(work)).max())
    if not scale > 0:
        raise ValueError("no excitation")
    record = dict(
        history_sha256=sha256(folder / "history.csv"),
        case_sha256=sha256(folder / "case.json"),
        fields_sha256=sha256(folder / "fields.npz"),
        cell_count=len(mesh.cells),
        steps=c.steps,
        peak_tip_m=abs(h["tip_z_m"]).max(),
        max_ratio=h["ratio"].max(),
        max_iterations=int(max(h["iterations"])),
        retries=int(np.count_nonzero(h["discarded_trials"])),
        mass_kg=solid.mass,
        first_mode_Hz=metadata["dry_clamped_first_Hz"],
        max_relative_balance=abs(change).max() / scale,
        max_energy_error_J=abs(change).max(),
        reference_J=scale,
        peak=summary["envelope"],
        chambers=chambers,
        min_separation=h["min_separation_ratio"].min(),
        layer_counts=layers.sum(axis=2),
        elastic_share=energy_fraction,
        **eq,
    )
    return record, h, trace_keys, (metadata["source_sha256"], metadata["astra_sha256"])


def measure(root, *, growth=None, configs=None):
    """Keep complete history extrema and selected traces for stand-alone review."""
    data = dict(cases()) if configs is None else configs
    jobs = {k: (root / ("pockets-" + k), cfg, None) for k, cfg in data.items()}
    update = None
    if growth is not None:
        update, _ = evolution(growth, jobs["loaded"][0])
        for row in update["cycles"]:
            j = f"{row['cycle']:03d}"
            jobs["cut-" + j] = (growth / ("flow-" + j), data["loaded"], growth / ("design-" + j))
    records, raw, traces = {}, {}, {}
    versions = None
    for label, args in jobs.items():
        metrics, h, keys, hashes = inspect(*args)
        if versions is not None and versions != hashes:
            raise ValueError("different code versions in comparison")
        versions = hashes
        records[label] = metrics
        raw[label] = h
        traces[label] = {key: h[key] for key in keys}
    deltas = {}
    for label, ref in (
        ("loaded", "passive"),
        ("passive", "empty"),
        *((x, "loaded") for x in jobs if x.startswith("cut-")),
    ):
        a, b = raw[label], raw[ref]
        _near(a["time_s"], b["time_s"], "different clocks")
        delta = {}
        for k in ("tip_z_m", "lift_N", "cell_stress_Pa"):
            diff = a[k] - b[k]
            delta[k] = dict(
                max_abs=abs(diff).max(), relative_l2=np.linalg.norm(diff) / np.linalg.norm(b[k])
            )
        deltas[label + "_vs_" + ref] = delta
    return dict(
        input=data["loaded"],
        runs=records,
        comparison=deltas,
        evolution=update,
        traces=traces,
        astra_sha256=versions[1],
        source_sha256=versions[0],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--generate", action="store_true")
    task.add_argument("--runs", type=Path)
    p.add_argument("--growth", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose an unused output path")
    if args.generate:
        if args.growth:
            p.error("supply the redesign directory only for postprocessing")
        generate(args.out)
    else:
        save_json(args.out, measure(args.runs, growth=args.growth))


if __name__ == "__main__":
    main()
