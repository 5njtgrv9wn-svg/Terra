"""Audit a one-way receiver against the actual rigid and moving histories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.one_way import control, integrate
from tools.replay_events import read
from tools.steady_inlet import peak, project

DEFAULT = Path(__file__).resolve().parents[1] / "docs/studies/steady-inlet.json"


def match_history(original, current, steps):
    """Require the original physical samples, including any interim wall diagnostic."""
    with original.open() as raw, current.open() as trial:
        old, new = csv.DictReader(raw), csv.DictReader(trial)
        if not {"step", "time_s", "CL", "CM", "CD", "root_bending_Nm"} <= set(old.fieldnames):
            raise ValueError("incomplete rigid measurements")
        if not set(old.fieldnames) <= set(new.fieldnames):
            raise ValueError("missing original rigid signal")
        for i in range(1, steps + 1):
            a, b = next(old, None), next(new, None)
            if a is None or b is None or int(a["step"]) != i or any(a[k] != b[k] for k in a):
                raise ValueError(f"rigid history changed at step {i}")
        if next(old, None) is not None or next(new, None) is not None:
            raise ValueError("unexpected trailing history")
    return len(old.fieldnames)


def verify_load(rigid, receiver, modes, modal):
    """Repeat the virtual-work projection independently at the archived 3-D frames."""
    with (
        np.load(rigid / "fields.npz", allow_pickle=False) as a,
        np.load(receiver / "fields.npz", allow_pickle=False) as b,
    ):
        for key in ("points", "node_ids", "cells", "step", "force"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"fixed-wall field changed: {key}")
        ix = a["step"] - 1
        if len(ix) < 2 or ix[0] != 0 or ix[-1] != len(modal) - 1 or np.any(np.diff(ix) <= 0):
            raise ValueError("invalid fixed frame times")
        vectors = a["force"].reshape(len(ix), -1)
        loads = vectors @ modes.reshape(len(modes), -1).T
        scale = max(float(np.max(abs(loads))), 1e-20)
        defect = float(np.max(abs(loads - modal[ix])) / scale)
        if not np.isfinite(defect) or defect > 1e-10:
            raise ValueError("inconsistent force projection")
        return len(ix), defect


def response(path, metadata, t, frequency, step):
    data = metadata["one_way"]
    if data["response_sha256"] != sha256(path / "response.npz"):
        raise ValueError("modified response")
    out = {}
    with np.load(path / "response.npz", allow_pickle=False) as a:
        hz, loads = a["dry_hz"], a["modal_load"]
        if not np.array_equal(hz, data["dry_hz"]) or loads.shape != (len(t), len(hz)):
            raise ValueError("unmatched basis or physical steps")
        for label, mass in data["modal_mass_ratio"].items():
            r = integrate(loads, step, hz, data["damping_beta_s"], mass)
            for key, values in r.items():
                if not np.allclose(a[label + "_" + key], values, rtol=5e-11, atol=1e-16):
                    raise ValueError("reconstructed modal response differs")
            tip, twist = (r["coordinates"] @ a["tip_map"]).T
            if not (
                np.allclose(a[label + "_tip_z_m"], tip, rtol=1e-11, atol=1e-15)
                and np.allclose(a[label + "_twist_deg"], twist, rtol=1e-11, atol=1e-14)
            ):
                raise ValueError("unmatched sensors")
            late = np.arange(len(t) // 2, len(t))
            h = tip[late]
            stats = peak(t[late], h)
            energy = r["elastic_J"] + r["kinetic_J"]
            scale = max(float(np.sum(abs(r["work_J"]))), float(np.max(energy)), 1e-25)
            out[label] = dict(
                mass_ratio=mass,
                peak_tip_m=float(np.max(abs(tip))),
                late=stats,
                half_rms_m=[float(np.std(tip[k])) for k in np.array_split(late, 2)],
                common=project(t[late], h, frequency) if frequency else None,
                late_mean_energy_by_mode_J=np.mean(energy[late], axis=0),
                relative_work_defect=np.max(abs(r["energy_residual_J"])) / scale,
                tip_z_m=tip,
            )
    return out


def compare(root, archive, key, path):
    moving, fixed = (archive["items"][key + k] for k in ("", "-rigid"))
    original = root / fixed["run"]
    meta, cfg = read(path, "metadata"), read(path, "receiver")
    state = read(path, "status")
    c, rigid = control(cfg)
    flex = dict(moving["case"])
    flex.pop("link_retry", None)
    if not (cfg == flex and rigid == fixed["case"] == read(path, "case")):
        raise ValueError("unmatched geometry, clock or forcing")
    if state["status"] != "complete" or state["samples"] != c.steps:
        raise ValueError("incomplete fixed receiver")
    if (
        meta["astra_sha256"] != fixed["source_sha256"]
        or meta["astra_sha256"] != moving["source_sha256"]
    ):
        raise ValueError("different flow builds")
    m = root / moving["run"] / "history.csv"
    f = original / "history.csv"
    if sha256(m) != moving["sha256"]["history.csv"] or sha256(f) != fixed["sha256"]["history.csv"]:
        raise ValueError("changed two-way or fixed history")
    nfields = match_history(f, path / "history.csv", c.steps)
    with np.load(path / "response.npz", allow_pickle=False) as data:
        nframes, defect = verify_load(original, path, data["modes"], data["modal_load"])
    with m.open() as h:
        names = h.readline().strip().split(",")
        time, actual = np.loadtxt(
            h, delimiter=",", usecols=[names.index("time_s"), names.index("tip_z_m")]
        ).T
    if len(time) != c.steps or not np.allclose(
        time, c.dt * np.arange(1, c.steps + 1), rtol=1e-11, atol=1e-15
    ):
        raise ValueError("invalid physical clock")
    if not np.isclose(moving["dry_Hz"], meta["one_way"]["dry_hz"][0], rtol=1e-7, atol=1e-9):
        raise ValueError("dry frequencies disagree")
    freq = moving["common"].get("CL", {}).get("frequency_Hz")
    predicted = response(path, meta, time, freq, c.dt)
    late = slice(c.steps // 2, None)
    baseline = np.std(actual[late])
    if not np.isclose(baseline, moving["peaks"]["tip_z_m"]["std"], rtol=1e-10, atol=1e-16):
        raise ValueError("inconsistent observed tip RMS")
    shown = np.unique(np.linspace(c.steps // 2, c.steps - 1, 720, dtype=int))
    trace = dict(time_s=time[shown], two_way_m=actual[shown])
    for name, entry in predicted.items():
        trace[name + "_m"] = entry.pop("tip_z_m")[shown]
        rms = entry["late"]["std"]
        entry["moving_over_passive_rms"] = baseline / rms if rms > 1e-14 else None
    return dict(
        moving=moving["run"],
        fixed=fixed["run"],
        receiver=path.name,
        steps=c.steps,
        dt_s=c.dt,
        identical_signals=nfields,
        identical_nodal_frames=nframes,
        relative_projection_error=defect,
        metadata=meta["one_way"],
        sha256={
            k: sha256(path / k)
            for k in ("history.csv", "metadata.json", "receiver.json", "fields.npz")
        },
        two_way=moving["peaks"]["tip_z_m"],
        two_way_half_rms_m=[q["std"] for q in moving["halves"]["tip_z_m"]],
        two_way_common=moving["common"].get("tip_z_m"),
        common_frequency_Hz=freq,
        passive=predicted,
        trace=trace,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--study", type=Path, default=DEFAULT)
    p.add_argument("--cases", nargs="+", required=True, help="for example diffuse-16 sharp-16")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or len(set(args.cases)) != len(args.cases):
        p.error("use distinct cases and a new output path")
    archive = json.loads(args.study.read_text())
    results = {}
    for k in args.cases:
        label = archive["items"][k + "-rigid"]["run"].replace("-rigid-", "-")
        results[k] = compare(args.runs, archive, k, args.runs / ("passive-" + label))
    save_json(args.out, dict(results=results, source=sha256(args.study)))


if __name__ == "__main__":
    main()
