"""Verify support layouts for the three-fluid wing before replaying the flow."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from terra.layup import clamped_wing
from terra.output import save_json, sha256
from terra.panel_audit import audit
from terra.pockets import masks
from terra.wing import WingCase
from terra.wing_clearance import retained

CASES = Path(__file__).resolve().parents[1] / "cases"
FLOOR = 0.95
PRESSURE = 2100.0


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def layouts():
    original = read(CASES / "audit" / "wing-enclosed-unsupported.json")
    yield "old", original
    for spars, ribs in [
        ([10], []),
        ([10], [12]),
        ([10], [13]),
        ([10], [11, 13]),
        ([9, 10], [12]),
        ([9, 10], [13]),
        ([9, 10], [11, 13]),
        ([8, 10], [13]),
        ([8, 9, 10], [13]),
    ]:
        name = "".join("s" + str(i) for i in spars) + "".join("r" + str(i) for i in ribs)
        yield name, dict(original, spars=spars, ribs=ribs)


def select(rows):
    """Compare compliance only among cuts meeting both static gap conditions."""
    eligible = [
        k
        for k, v in rows.items()
        if min(v[t]["minimum"]["ratio"] for t in ("uniform", "static")) >= FLOOR
    ]
    if not eligible:
        raise ValueError("no screened candidate meets the required gap")
    return min(eligible, key=lambda k: rows[k]["compliance_J"])


def rejection(source, failed, cut):
    status = read(failed / "status.json")
    meta = read(failed / "metadata.json")
    if (
        status["status"] != "failed"
        or not status.get("error", "").startswith("wing clearance lost")
        or read(failed / "case.json") != read(source / "case.json")
        or meta["design_sha256"] != cut["binary_sha256"]
        or meta["astra_sha256"] != read(source / "metadata.json")["astra_sha256"]
    ):
        raise ValueError("expected interrupted unsupported wing with intact provenance")
    last = None
    trace = []
    with (failed / "history.csv").open() as stream:
        for i, row in enumerate(csv.DictReader(stream), 1):
            if (
                int(row["step"]) != i
                or not float(row["min_separation_ratio"]) > 0
                or not 0 <= float(row["ratio"]) <= 1
            ):
                raise ValueError("invalid accepted prefix")
            last = row
            if i == 1 or i % 12 == 0 or i == status["samples"]:
                trace.append(
                    [float(row[k]) for k in ("time_s", "min_separation_ratio", "cell_stress_Pa")]
                )
    if not last or int(last["step"]) != status["samples"]:
        raise ValueError("missing accepted prefix before closure")
    return dict(
        accepted_steps=status["samples"],
        trace_columns=["time_s", "min_separation_ratio", "cell_stress_Pa"],
        trace=trace,
        history_sha256=sha256(failed / "history.csv"),
        time_s=float(last["time_s"]),
        last_separation_ratio=float(last["min_separation_ratio"]),
        last_stress_Pa=float(last["cell_stress_Pa"]),
        last_stress_cell=int(last["stress_cell_id"]),
        trial_failure=status["error"],
    )


def report(source, folder, *, failed=None, chosen=None):
    """Reconstruct all volume fractions and repeat every full-space static solve."""
    raw = read(source / "case.json")
    config = WingCase(**{k: v for k, v in raw.items() if k != "kind"})
    base = clamped_wing(config, config.structural_geometry)
    volumes = base.volumes
    void, wall = masks(config)
    if not void.any() or raw["shape"] != [12, 16, 6]:
        raise ValueError("need the sealed wing envelope")
    reference = read(source / "metadata.json")
    source_hash = sha256(source / "fields.npz")
    rows = {}
    for key, design in layouts():
        run = folder / key
        meta = read(run / "metadata.json")
        if (
            read(run / "case.json") != design
            or meta["load_sha256"] != source_hash
            or meta["source_sha256"] != reference["source_sha256"]
        ):
            raise ValueError(f"unexpected design, source or loads for {key}")
        output = read(run / "summary.json")
        result = audit(source, run, pressure_Pa=PRESSURE)
        support = retained(config.shape, design.get("spars", []), design.get("ribs", [])) | wall
        with np.load(run / "binary.npz", allow_pickle=False) as data:
            ids = data["cell_ids"]
            fraction = volumes[ids].sum() / volumes.sum()
            if (
                fraction > design["design"]["volume_fraction"] + 1e-10
                or not np.isclose(fraction, output["binary_volume_fraction"], atol=1e-12, rtol=0)
                or not output["binary_surface"]["after"]["manifold"]
                or len(ids) != output["binary_cells"]
            ):
                raise ValueError("inconsistent physical design")
        occupied = np.zeros(len(volumes), dtype=bool)
        occupied[ids] = True
        rows[key] = dict(
            layers=occupied.reshape(config.shape).sum(axis=2),
            sampled_minimum=[
                [r["step"] * config.dt, r["static"]["ratio"]] for r in result["snapshots"]
            ],
            design=design,
            binary_sha256=sha256(run / "binary.npz"),
            protected_fraction=volumes[support].sum() / volumes.sum(),
            volume_fraction=fraction,
            cells=len(ids),
            mass_kg=output["binary_mass_kg"],
            compliance_J=output["binary_compliance_J"],
            design_loads=len(output["binary_case_compliance_J"]),
            uniform=result["uniform"],
            static=result["static"],
            saved_loads=len(result["snapshots"]),
        )
    best = select(rows)
    if chosen and (
        rows[best]["binary_sha256"] != sha256(chosen / "binary.npz")
        or read(chosen / "case.json") != rows[best]["design"]
    ):
        raise ValueError("the coupled replay used a different cut")
    return dict(
        source_case_sha256=sha256(source / "case.json"),
        chamber=void.reshape(config.shape).any(axis=2),
        source_fields_sha256=source_hash,
        pressure_Pa=PRESSURE,
        minimum_ratio=FLOOR,
        rows=rows,
        selected=best,
        unsupported=rejection(source, failed, rows["old"]) if failed else None,
        replay_checked=chosen is not None,
        over_budget_example_fraction=volumes[retained(config.shape, [10], [12, 14]) | wall].sum()
        / volumes.sum(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--generate", type=Path)
    modes.add_argument("--runs", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--failed", type=Path)
    p.add_argument("--chosen", type=Path)
    a = p.parse_args()
    if a.generate:
        if a.source or a.out or a.failed or a.chosen:
            p.error("--generate only writes the input files")
        a.generate.mkdir(parents=True, exist_ok=False)
        for key, design in layouts():
            save_json(a.generate / (key + ".json"), design)
    else:
        if not a.source or not a.out:
            p.error("--runs needs --source and --out")
        save_json(a.out, report(a.source, a.runs, failed=a.failed, chosen=a.chosen))


if __name__ == "__main__":
    main()
