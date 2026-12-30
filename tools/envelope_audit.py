"""Run and verify a full-time stress envelope against the earlier coupled replay.

Use existing supplies of all prescribed geometries. No filters on stress or force.
"""

from __future__ import annotations

import argparse
import csv
import shlex
from pathlib import Path

import numpy as np

from terra.envelope import load_envelope
from terra.layup import clamped_wing
from terra.loads import load_path
from terra.output import save_json, sha256
from terra.solid_hex import N
from terra.wing import WingCase
from tools.evolution_audit import read
from tools.wing_replay import DESIGNS, _geometry, audit, case

STANDARD = ("solid", "harmonic-final", "compliance", "stress")


def original(folder, tag, level):
    name = f"{tag}-n{level}-full"
    path = folder / f"replay-{name}"
    c = case(level, 0)
    status = read(path, "status")
    if status["status"] == "failed":
        if status.get("exception") != "ConvergenceError":
            raise ValueError("check original failure first")
        path = folder / f"recovered-{name}"
        c.update(link_retry=True)
    if read(path, "case") != c or read(path, "status")["status"] != "complete":
        raise ValueError(f"need an accepted matching full replay at {path}")
    return path, name, c


def generate(root, target, tags, levels):
    target.mkdir(parents=True, exist_ok=False)
    for level in levels:
        for tag in tags:
            _, key, c = original(root, tag, level)
            design = DESIGNS[tag][0]
            for pilot in (True, False):
                cfg = dict(c, track_extrema=True)
                name = ("pilot-" if pilot else "") + "envelope-" + key
                if pilot:
                    cfg.update(steps=6 * level, snapshots=3, checkpoint_every=0)
                src = target / (name + ".json")
                save_json(src, cfg)
                cmd = ["terra", "run", str(src), "--out", str(root / name)]
                if design:
                    cmd.extend(["--design", str(root / design)])
                print(shlex.join(cmd))


def history(reference, path, count):
    """Check all shared values before reading the four added fields."""
    fields = ["cell_stress_Pa", "stress_cell_id", "stress_gauss", "cell_energy_J"]
    stored = []
    with (reference / "history.csv").open() as f, (path / "history.csv").open() as g:
        base, new = csv.DictReader(f), csv.DictReader(g)
        if set(new.fieldnames) != set(base.fieldnames).union(fields):
            raise ValueError("unexpected observation columns")
        for i, b in enumerate(base, 1):
            v = next(new, None)
            if v is None or int(v["step"]) != i or any(v[k] != x for k, x in b.items()):
                raise ValueError(f"monitor altered history at step {i}")
            stored.append([float(v[k]) for k in fields + ["elastic_J"]])
        if len(stored) != count or next(new, None) is not None:
            raise ValueError("truncated or extra observations")
    x = np.asarray(stored)
    if (
        not np.isfinite(x).all()
        or x.min() < 0
        or np.any(x[:, 1:3] != np.round(x[:, 1:3]))
        or np.max(x[:, 2]) > 7
    ):
        raise ValueError("invalid stress or work observations")
    return x.T


def deviatoric_vm(components):
    """Principal stress invariant, using a symmetric matrix rather than Voigt formula."""
    values = np.asarray(components)
    tensor = values[..., np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])]
    trace = np.trace(tensor, axis1=-2, axis2=-1)
    dev = tensor - trace[..., None, None] * np.eye(3) / 3
    return np.sqrt(1.5 * np.sum(dev * dev, axis=(-2, -1)))


def column_maps(shape, ids, volume, stress, energy_density):
    """Aggregate along the original through-thickness index, including regrown cells."""
    i, j, _ = np.unravel_index(ids, shape)
    if np.unique(ids).size != len(ids) or np.any(volume <= 0):
        raise ValueError("invalid material volume or repeated cell")
    count = np.zeros(shape[:2], dtype=int)
    energy = np.zeros(shape[:2])
    peak = np.zeros(shape[:2])
    np.add.at(count, (i, j), 1)
    np.add.at(energy, (i, j), volume * energy_density)
    np.maximum.at(peak, (i, j), stress)
    if energy.sum() <= 0 or not np.isfinite(energy).all() or not np.isfinite(peak).all():
        raise ValueError("a loaded structure with finite energy and stress is required")
    return dict(
        cell_count=count,
        peak_stress_Pa=peak,
        mean_elastic_J=energy,
        energy_fraction=energy / energy.sum(),
    )


def check_one(root, tag, n):
    ref, key, c = original(root, tag, n)
    path = root / ("envelope-" + key)
    if (
        read(path, "case") != dict(c, track_extrema=True)
        or read(path, "status")["status"] != "complete"
    ):
        raise ValueError(f"missing complete monitored run at {path}")
    before, after = read(ref, "metadata"), read(path, "metadata")
    for field in ("design_sha256", "astra", "astra_sha256", "cells", "restart_step", "rayleigh_s"):
        if before.get(field) != after.get(field):
            raise ValueError(f"changed {field}")
    strict = {f.name: sha256(f) for f in ref.glob("retry-*.json")}
    if strict != {f.name: sha256(f) for f in path.glob("retry-*.json")}:
        raise ValueError("monitor changed the recorded geometry retries")
    vm, ids, gp, physical, energy = history(ref, path, c["steps"])
    p = int(vm.argmax())
    peak = vm[p]
    cfg = WingCase(**{k: v for k, v in c.items() if k != "kind"})
    mesh, digest = _geometry(root, tag, cfg.structural_geometry)
    if digest != after.get("design_sha256"):
        raise ValueError("binary design does not match")
    solid = clamped_wing(cfg, mesh)
    report = read(path, "summary")["envelope"]
    with np.load(path / "fields.npz") as f, np.load(ref / "fields.npz") as old:
        if set(f.files) != set(old.files) or any(not np.array_equal(f[k], old[k]) for k in f.files):
            raise ValueError("monitor altered stored physical fields")
        a = load_envelope(path, f, report)
        columns = column_maps(
            mesh.shape, mesh.cell_ids, f["volume"], a["max_stress_Pa"], a["mean_density_J_m3"]
        )
        saved = f["step"].astype(int) - 1
        snap = f["peak_von_mises"]
        if not np.allclose(snap.max(axis=1), vm[saved], rtol=1e-11, atol=1e-12):
            raise ValueError("frame stress disagrees with endpoint")
    u = a["critical_u"]
    q = int(a["critical_cell"])
    g = int(a["critical_gauss"])
    _, stress, _ = solid.gauss(u)
    all_vm = deviatoric_vm(stress)
    if not (
        report["first_step"] == 1
        and report["accepted_steps"] == len(vm)
        and p + 1 == report["stress_step"]
        and ids[p] == mesh.cell_ids[q]
        and gp[p] == g
        and np.isclose(peak, all_vm[q, g], rtol=1e-11, atol=1e-10)
        and np.allclose(all_vm.max(axis=1), a["critical_peak_von_mises"], rtol=1e-10, atol=1e-9)
        and np.allclose(stress[q, g], a["critical_stress_components_Pa"], rtol=1e-10, atol=1e-9)
    ):
        raise ValueError("critical state cannot reproduce the time record")
    checked = load_path(path, all_steps=True)
    mean = (energy[0] + energy[-1] + 2 * energy[1:-1].sum()) / (2 * (len(energy) - 1))
    relative = abs(physical - energy).max() / energy.max()
    if relative > 1e-8 or not np.isclose(checked["mean_elastic_J"], mean, rtol=1e-8, atol=1e-15):
        raise ValueError("stored elastic energy is inconsistent with assembled stiffness")
    if not np.isclose(peak, columns["peak_stress_Pa"].max(), rtol=1e-12) or not np.isclose(
        checked["mean_elastic_J"], columns["mean_elastic_J"].sum(), rtol=1e-10, atol=1e-15
    ):
        raise ValueError("column projections do not recover total energy and global peak")
    # Spanwise traces retain only the largest value across each material station.
    xyz = np.array(np.unravel_index(mesh.cell_ids, mesh.shape))
    span = np.zeros(mesh.shape[1])
    np.maximum.at(span, xyz[1], a["max_stress_Pa"])
    # Preserve extremes in every bucket for plotting.
    samples = np.array_split(np.arange(len(vm)), min(len(vm), 400))
    idx = np.unique(
        np.r_[saved, [b[vm[b].argmax()] for b in samples], [b[vm[b].argmin()] for b in samples]]
    )
    blocks = [
        slice(0, c["ramp_steps"]),
        slice(c["ramp_steps"], len(vm) // 2),
        slice(len(vm) // 2, None),
    ]
    return dict(
        key=key,
        source=ref.name,
        monitored=path.name,
        verified_samples=len(vm),
        verified_snapshots=len(saved),
        identical_retry_records=len(strict),
        design_sha256=digest,
        sha256={
            k: sha256(path / k)
            for k in ("history.csv", "metadata.json", "envelope.npz", "case.json")
        },
        mass_kg=solid.mass,
        dt_s=cfg.dt,
        peak_Pa=peak,
        peak_step=p + 1,
        peak_cell_id=ids[p],
        peak_ijk=xyz[:, q],
        peak_gauss=g,
        peak_location_m=N[g] @ mesh.points[mesh.cells[q]],
        peak_cell_center_m=mesh.points[mesh.cells[q]].mean(axis=0),
        peak_stress_components_Pa=stress[q, g],
        sampled_Pa=snap.max(),
        missed_fraction=1 - snap.max() / peak,
        peak_by_phase_Pa=[vm[w].max() for w in blocks],
        energy_max_relative_error=relative,
        load_path=checked,
        max_by_span_Pa=span,
        columns=columns,
        trace=dict(step=idx + 1, stress_Pa=vm[idx], sampled_step=saved + 1, sampled_Pa=vm[saved]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--levels", nargs="+", choices=[16, 24], type=int, default=[16])
    p.add_argument("--designs", nargs="+", choices=sorted(DESIGNS), default=STANDARD)
    p.add_argument(
        "--generate", action="store_true", help="prepare inputs from the earlier completed runs"
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new output path")
    if args.generate:
        generate(args.runs, args.out, args.designs, args.levels)
        return
    prior = audit(args.runs, levels=args.levels, modes=[0], designs=args.designs, retries=True)
    results = {}
    for n in args.levels:
        for tag in args.designs:
            row = check_one(args.runs, tag, n)
            old = prior["runs"][row["key"]]
            row["tip_m"] = old["tip_m"]
            results[row["key"]] = row
    save_json(args.out, dict(astra_sha256=prior["astra_sha256"], runs=results))


if __name__ == "__main__":
    main()
