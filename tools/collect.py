"""Collect compact, machine-readable evidence from completed Terra cases.

Usage after installing Terra in the current environment:
python tools/collect.py --out NEW_DIR runs/beam runs/gust runs/comparisons

This tool writes configurations, metrics and checksums, excluding raw restart
data. Supply trusted simulation folders containing no private model inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from terra.loads import load_path
from terra.output import save_json, sha256
from terra.response import analyze, dominant, harmonic
from terra.study import estimate


def read(path, name):
    return json.loads((path / (name + ".json")).read_text())


def identity(meta):
    # Digest the source manifest without platform-specific installation paths.
    data = json.dumps(meta["source_sha256"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def record(path):
    cfg = read(path, "case")
    kind = cfg["kind"]
    status = read(path, "status")
    if status["status"] != "complete":
        raise ValueError(f"run is incomplete: {path.name}")
    meta = read(path, "metadata")
    hashes = {
        p.name: sha256(p)
        for p in sorted(path.iterdir())
        if p.is_file()
        and p.suffix in (".json", ".csv", ".npz", ".npy", ".vtu", ".obj")
        and p.name not in {"rates.json", "response.json", "analysis.json"}
    }
    rec = dict(
        case=cfg,
        execution=status,
        hashes=hashes,
        source_manifest_sha256=identity(meta),
        environment={k: meta[k] for k in ("python", "numpy", "scipy", "platform")},
    )
    features = (
        "astra_sha256",
        "astra",
        "shape",
        "cells",
        "markers",
        "structural_mass_kg",
        "effective_mass_kg",
        "total_dry_mass_kg",
        "mounted_frequencies_Hz",
        "ritz_frequencies_Hz",
        "mechanics",
        "enhanced_strain",
        "periodic_span",
        "frequencies_Hz",
        "dry_clamped_first_Hz",
        "rayleigh_s",
        "probe_xyz_m",
        "reynolds",
        "lattice_dt_s",
        "design_sha256",
        "load_sha256",
        "seed_sha256",
        "input_sha256",
        "initial_mass_kg",
        "initial_fields_sha256",
        "initial_tip_m",
        "previous_loads",
        "protected_cells",
        "cell_count",
        "load_case_count",
        "free_cells",
        "reference_area_m2",
        "dt_s",
        "steps",
        "parameters",
        "restart_step",
        "rotary_inertia_kg_m2",
        "effective_inertia_kg_m2",
        "displaced_inertia_kg_m2",
        "stiffness_Nm_rad",
        "damping_Nms_rad",
        "pitch_axis_x_m",
        "release_step",
        "hold_chords",
        "time_unit_s",
        "moment_unit_Nm",
        "mirrored_specimens",
        "lattice_sound_m_s",
        "lattice_inflow_mach",
        "acoustic_phase_60_rad",
        "submerged_force_N",
        "actual_area_coefficient_factor",
        "modeled_chord_m",
        "span_extent_m",
        "release_deflection_m",
        "release_sha256",
        "release_load_sha256",
        "geometry",
        "speed_m_s",
        "mirror_root",
        "chord_panels",
        "span_panels",
        "wake_chords",
        "bore_model",
        "fluid_nodes",
        "fluid_cells",
        "fluid_volume_m3",
        "fluid_mass_kg",
        "acoustic_Courant_min_edge",
        "transverse_added_kg_m",
        "support_motion",
        "strain_axes",
        "marker_kernel",
        "dry_frequencies_Hz",
    )
    rec.update({k: meta[k] for k in features if k in meta})
    if kind == "validation":
        rec["comparisons"] = read(path, "comparisons")
        return rec
    rec["summary"] = read(path, "summary")
    if kind in ("solid", "tube", "wing", "sandwich", "crossflow") and not (
        kind == "wing" and cfg.get("mount") and not cfg["modes"]
    ):
        start = cfg["steps"] // 2 + 1 if kind == "wing" else 0
        rec["loads"] = load_path(
            path,
            first_step=start,
            modes=bool(kind == "wing" and cfg["modes"] and not cfg.get("mount")),
        )
    if kind == "wing":
        rec["response"] = analyze(path)
        if cfg.get("mount") and cfg.get("gust_cycles") and cfg.get("gust_frequency_Hz"):
            # The supplied spring cases finish their pulse at 1/6 s.
            after = max(
                0.30,
                cfg["gust_cycles"] / cfg["gust_frequency_Hz"]
                + 2 * cfg["chord_m"] / cfg["speed_m_s"],
            )
            if (cfg["steps"] - 10) * meta["lattice_dt_s"] > after:
                rec["post_pulse"] = analyze(path, after=after)
        if isinstance(cfg["material"], list) and cfg.get("mechanics", "linear") == "linear":
            from terra.ply import report

            rec["layers"] = report(path)
    if kind in ("hydrofoil", "crossflow"):
        rec["resolution"] = estimate(cfg)
    if kind in ("wing", "rigid-wing", "pitch"):
        rec["resolution"] = estimate(cfg)
        if (path / "wake.npz").exists():
            from terra.wake import analyze_wake

            rec["wake"] = analyze_wake(path)
        data = np.genfromtxt(path / "history.csv", names=True, delimiter=",")
        t = data["time_s"]
        select = t >= 0.5 * (t[-1] + t[0])
        f = cfg.get("gust_frequency_Hz", 0.0)
        force = cfg.get("gust_amplitude_m_s", 0.0) and f and not cfg.get("gust_cycles", 0)
        means = {}
        for key in (
            "CL",
            "CD",
            "CM",
            "wake_z_m_s",
            "upstream_z_m_s",
            "slip_rms_m_s",
            "upper_p_Pa",
            "inlet_p_Pa",
            "downstream_p_Pa",
        ):
            if key not in data.dtype.names:
                continue
            y = data[key][select]
            means[key] = dict(mean=y.mean(), std=y.std(), min=y.min(), max=y.max())
            if len(y) >= 8:
                means[key]["spectrum"] = dominant(t[select], y)
            if force and f * np.ptp(t[select]) >= 1:
                means[key]["harmonic"] = harmonic(t[select], y, f)
        rec["late_half"] = means
        rec["effective_MLUPS"] = (
            1.0e-6 * float(np.prod(meta["astra"]["shape"])) * len(t) / status["elapsed_s"]
        )
    return rec


def collect(out, folders):
    paths = sorted(map(Path, folders))
    if len(set(p.name for p in paths)) != len(paths):
        raise ValueError("choose distinct run names")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifests = {}
    for p in paths:
        obj = record(p)
        manifests[obj["source_manifest_sha256"]] = read(p, "metadata")["source_sha256"]
        save_json(out / (p.name + ".json"), obj)
        print(p.name, flush=True)
    save_json(out / "sources.json", manifests)
    with (out / "sha256.txt").open("x") as f:
        for path in sorted(out.glob("*.json")):
            print(sha256(path), path.name, sep="  ", file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collect(args.out, args.runs)
