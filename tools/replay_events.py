"""Prove a retried trajectory reproduces the strict run until its rejection."""

from __future__ import annotations

import csv
import json
import shlex
from pathlib import Path

import numpy as np

from terra.link_retry import MAX_GAP_DX
from terra.output import save_json, sha256


def read(path, name):
    return json.loads((path / (name + ".json")).read_text())


def eligible(path, config):
    status = read(path, "status")
    if status["status"] != "failed" or status.get("exception") != "ConvergenceError":
        raise ValueError(f"expected a rejected coupling step in {path}")
    if read(path, "case") != config or config.get("link_retry"):
        raise ValueError("a recovered replay needs the original strict configuration")
    return status


def prepare(target, root, original, config, design):
    """Prepare a separate input only for a failed strict case. Never overwrite answers."""
    if not (original / "status.json").is_file() or read(original, "status")["status"] != "failed":
        return None
    eligible(original, config)
    name = original.name.replace("replay-", "recovered-", 1)
    output = root / name
    if output.exists():
        return f"# Existing trajectory to audit: {output}"
    path = target / (name + ".json")
    save_json(path, dict(config, link_retry=True))
    return shlex.join(["terra", "run", str(path), *design, "--out", str(output)])


def check_event(log, row, limit):
    iteration = int(row["step"])
    rejected = log["rejected"]
    signatures = log["signatures"]
    if not (
        log["accepted"] is True
        and log["step"] == iteration
        and len(rejected) == log["rejected_iterations"] == int(row["discarded_trials"]) == limit
        and len(signatures) == min(12, limit)
        and log["gap_limit_dx"] == MAX_GAP_DX
        and 0 <= log["geometry_gap_dx"] <= MAX_GAP_DX
        and log["retry_iterations"] == int(row["iterations"])
        and 0 <= log["retry_ratio"] <= 1
        and rejected[-1]["ratio"] > 1
    ):
        raise ValueError(f"invalid retry at step {iteration}")
    # Count disjoint visits to the same topology, including the entry
    # before a sequence of identical classifications.
    repeated = any(
        s != signatures[i - 1] and s in signatures[: i - 1]
        for i, s in enumerate(signatures)
        if i > 1
    )
    chosen = min(rejected[-len(signatures) :], key=lambda r: r["regions"]["outer"]["u_m"])
    if not repeated or log["selected_iteration"] != chosen["iteration"]:
        raise ValueError("classification did not recur or incorrect surface chosen")
    for key, col in [
        ("retry_ratio", "ratio"),
        ("geometry_gap_dx", "geometry_gap_dx"),
        ("location_work_bound_J", "location_work_bound_J"),
        ("moment_defect_Nm", "moment_defect_Nm"),
        ("power_defect_W", "coupling_power_gap_W"),
    ]:
        if not np.isfinite(log[key]) or float(row[col]) != log[key]:
            raise ValueError(f"inconsistent {key} at step {iteration}")


def audit(original, path, config):
    original, path = Path(original), Path(path)
    failure = eligible(original, config)
    if (
        read(path, "case") != dict(config, link_retry=True)
        or read(path, "status")["status"] != "complete"
    ):
        raise ValueError("retry case or status does not match")
    before, after = read(original, "metadata"), read(path, "metadata")
    for k in ("design_sha256", "astra_sha256", "astra", "cells", "restart_step"):
        if before.get(k) != after.get(k):
            raise ValueError(f"retry changed {k}")
    limit = config["controls"].get("max_iter", 40)
    start = failure["samples"] + 1
    summary = read(path, "summary")
    event_files = set(path.glob("retry-*.json"))
    events = []
    extrema = {k: 0.0 for k in ("geometry_gap_dx", "location_work_bound_J", "moment_defect_Nm")}
    with (original / "history.csv").open() as src, (path / "history.csv").open() as dest:
        previous = csv.DictReader(src)
        length = 0
        for i, row in enumerate(csv.DictReader(dest), 1):
            length = i
            if int(row["step"]) != i:
                raise ValueError("out-of-order replay history")
            if i < start:
                old = next(previous, None)
                if old is None or any(row[k] != value for k, value in old.items()):
                    raise ValueError(f"replay differs before the first failure at step {i}")
            if int(row["discarded_trials"]) == 0:
                if any(float(row[k]) != 0.0 for k in extrema):
                    raise ValueError("unreported geometry change")
                continue
            logpath = path / f"retry-{i:08d}.json"
            log = json.loads(logpath.read_text())
            event_files.remove(logpath)
            check_event(log, row, limit)
            if not events and (i != start or log["rejected"] != failure["failed_iterations"]):
                raise ValueError("replay did not reproduce the original rejected trials")
            for k in extrema:
                extrema[k] = max(extrema[k], log[k])
            events.append(
                dict(
                    step=i,
                    selected=log["selected_iteration"],
                    gap_dx=log["geometry_gap_dx"],
                    sha256=sha256(logpath),
                )
            )
        if length != config["steps"] or next(previous, None) is not None:
            raise ValueError("incomplete prefix or trajectory")
    if (
        not events
        or event_files
        or len(events) != summary["retried_steps"]
        or len(events) * limit != summary["discarded_trials"]
        or any(summary["max_" + k] != v for k, v in extrema.items())
    ):
        raise ValueError("unaccounted retry or inconsistent summary")
    return dict(
        original=original.name,
        identical_steps=start - 1,
        rejected_ratio=failure["failed_iterations"][-1]["ratio"],
        rejected_sha256=sha256(original / "status.json"),
        original_history_sha256=sha256(original / "history.csv"),
        retries=len(events),
        max_gap_dx=extrema["geometry_gap_dx"],
        max_gap_m=extrema["geometry_gap_dx"] * after["astra"]["dx"],
        max_moment_defect_Nm=extrema["moment_defect_Nm"],
        max_location_work_bound_J=extrema["location_work_bound_J"],
        events=events,
    )
