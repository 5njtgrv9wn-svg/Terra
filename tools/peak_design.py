"""Does retaining one early stress event change a sealed wing under later loads?"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.design import saved_wing_loads
from terra.output import save_json, sha256
from terra.panel_audit import _model, audit
from terra.peak_load import augment
from terra.wing import WingCase
from tools.enclosed_study import cases, compare
from tools.repair_feedback import changes, coupled_histories, read


def settings(late, event):
    """Keep the supports, mass ceiling and optimization steps exactly the same."""
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "cases/wing-global-peak.json").read_text()
    )
    regular = expected.copy()
    del regular["include_global_peak"]
    if late != regular or event != expected or event["include_global_peak"] is not True:
        raise ValueError("only inclusion of the global maximum may differ")
    return late["first_step"]


def equal(actual, expected, message):
    if np.shape(actual) != np.shape(expected) or not np.allclose(
        actual, expected, rtol=1e-10, atol=1e-16
    ):
        raise ValueError(message)


def costs(work, steps, regular, peak):
    """Use either identical load sets or exactly the objective that was solved."""
    weights = np.isin(steps, regular)
    at = steps == peak
    if (
        np.count_nonzero(at) != 1
        or np.any(at & weights)
        or not len(regular)
        or not np.array_equal(steps[weights], regular)
        or not np.all(at | weights)
        or np.shape(work) != steps.shape
        or not np.isfinite(work).all()
        or np.min(work) < 0
    ):
        raise ValueError("expected one distinct early event and all the later loads")
    return dict(
        regular_mean_J=work[weights].mean(),
        combined_mean_J=work.mean(),
        event_J=work[at][0],
        event_share=work[at][0] / work.sum() if work.any() else None,
    )


def evaluate(folder, c, full, source, forces, steps, regular, event, *, with_peak):
    info = read(folder, "metadata")
    cfg = read(folder, "case")
    score = read(folder, "summary")
    if read(folder, "status")["status"] != "complete" or info["load_sha256"] != sha256(
        source / "fields.npz"
    ):
        raise ValueError("wrong load archive or incomplete design")
    selected = np.ones(len(steps), bool) if with_peak else np.isin(steps, regular)
    if not np.array_equal(steps[selected], info["steps"]) or info.get("global_peak") != (
        event if with_peak else None
    ):
        raise ValueError("unexpected design case set")
    with np.load(folder / "evolution.npz", allow_pickle=False) as e:
        if not np.array_equal(e["final_loads"], forces[selected]):
            raise ValueError("incorrect applied nodal loads")
    with np.load(folder / "binary.npz", allow_pickle=False) as cut:
        model = _model(c, full, cut, design=cfg)
        ids = model.mesh.cell_ids
        nodes = model.mesh.node_ids
        applied = forces[:, nodes]
        if np.any(forces[:, np.setdiff1d(np.arange(forces.shape[1]), nodes)]) or not np.array_equal(
            applied[selected], cut["loads"]
        ):
            raise ValueError("loads lost or changed on the binary cut")
        work = np.array([np.sum(f * model.solid.static(f)) for f in applied])
        equal(work[selected], score["binary_case_compliance_J"], "wrong individual compliance")
        equal(work[selected].mean(), score["binary_compliance_J"], "wrong objective")
    del model
    screen = audit(source, folder, include_global_peak=True, pressure_Pa=2100.0)
    checked = np.array([s["step"] for s in screen["snapshots"]])
    if not np.array_equal(
        checked, np.union1d(np.linspace(1, c.steps, c.snapshots, dtype=int), event["step"])
    ):
        raise ValueError("clearance failed to include all original frames and the early peak")
    gaps = [screen[k]["minimum"]["ratio"] for k in ("uniform", "static")]
    return dict(
        case=cfg,
        steps=steps[selected],
        cell_ids=ids,
        mass_kg=score["binary_mass_kg"],
        fraction=score["binary_volume_fraction"],
        compliance=costs(work, steps, regular, event["step"]),
        per_case_J=work,
        static=screen["static"],
        uniform=screen["uniform"],
        min_ratio=min(gaps),
        passed=min(gaps) >= 0.95,
        screened_steps=checked,
        sha256={
            k: sha256(folder / k)
            for k in ("summary.json", "case.json", "metadata.json", "evolution.npz", "binary.npz")
        },
    )


def dry(source, late, event):
    expected = dict(cases(extended=True, impulse=True))["impulse-long"]
    if read(source, "case") != expected:
        raise ValueError("need the 40,000-step sealed source")
    c = WingCase(**{k: v for k, v in expected.items() if k != "kind"})
    full = c.structural_geometry
    first = settings(read(late, "case"), read(event, "case"))
    snapshot = saved_wing_loads(c, full, source, first)
    forces, steps, peak = augment(c, full, source, snapshot, True)
    regular = snapshot[-1]
    if peak["step"] >= first or not peak["added"]:
        raise ValueError("global peak is not before the regular window")
    out = {}
    for name, d in (("regular", late), ("augmented", event)):
        out[name] = evaluate(
            d, c, full, source, forces, steps, regular, peak, with_peak=name == "augmented"
        )
    a, b = out["regular"]["cell_ids"], out["augmented"]["cell_ids"]
    return dict(
        source=sha256(source / "fields.npz"),
        peak=peak,
        common_steps=steps,
        designs=out,
        removed=np.setdiff1d(a, b),
        restored=np.setdiff1d(b, a),
    )


def feedback(data, source, late, event, before, after):
    cfg = dict(cases(extended=True, impulse=True))["impulse-long"]
    layouts = [("source", source, None), ("regular", before, late), ("augmented", after, event)]
    runs, raw, traces, shared = coupled_histories(cfg, layouts)
    for key, cut in data["designs"].items():
        if not cut["passed"]:
            raise ValueError("clearance gate failed")
        equal(cut["mass_kg"], runs[key]["mass_kg"], "replay used different mass")
    return dict(
        runs=runs,
        traces=traces,
        common=shared,
        changes=changes(runs["augmented"], runs["regular"]),
        differences=compare(raw["augmented"], raw["regular"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("source", "regular", "augmented"):
        p.add_argument(label, type=Path)
    p.add_argument("--flows", type=Path, nargs=2, metavar=("REGULAR", "AUGMENTED"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("provide a new result file")
    out = dry(a.source, a.regular, a.augmented)
    if a.flows:
        out["feedback"] = feedback(out, a.source, a.regular, a.augmented, *a.flows)
    save_json(a.out, dict(out, analysis_sha256=sha256(Path(__file__))))
    for k, r in out["designs"].items():
        print(k, len(r["cell_ids"]), r["static"]["peak_stress"], r["compliance"])


if __name__ == "__main__":
    main()
