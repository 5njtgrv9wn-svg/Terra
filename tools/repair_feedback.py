"""Compare a redistribution inside a sealed wing with two full coupled references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.enclosed_study import cases, compare, selection
from tools.pocket_study import inspect

COMMON = (
    "astra",
    "pockets",
    "material",
    "lattice_dt_s",
    "reference_area_m2",
    "mechanics",
    "reynolds",
    "source_sha256",
    "astra_sha256",
    "probe_xyz_m",
)


def read(path, name):
    return json.loads((path / (name + ".json")).read_text())


def verify_source(design, study, sources):
    """Tie both load histories, the wet envelope and the physical solid to the search."""
    if study["cut_binary_sha256"] != sha256(design / "binary.npz"):
        raise ValueError("redistributed geometry has changed")
    if len(study["histories"]) != len(sources):
        raise ValueError("missing input histories")
    for item, path in zip(study["histories"], sources):
        row = item["source"]
        for name in ("fields.npz", "envelope.npz", "case.json"):
            if row[name.split(".")[0] + "_sha256"] != sha256(path / name):
                raise ValueError("redistribution used different " + name)
    initial, final = study["initial_mass_kg"], study["final_mass_kg"]
    if not 0 < final <= initial * (1 + 1e-12):
        raise ValueError("redistribution exceeds its mass budget")


def match_motion(report, study):
    """Bind a nested dry comparison by exact design identity, not by its label."""
    key = "cut_binary_sha256"
    records = [report, *report.get("layer_options", {}).values()]
    matches = [r for r in records if r[key] == study[key]]
    if len(matches) != 1:
        raise ValueError("need one matching redistribution in prescribed-load report")
    candidate = matches[0]
    comparison = {"motion", "layer_options", "pressure_sweep"}
    if {k: v for k, v in candidate.items() if k not in comparison} != study:
        raise ValueError("prescribed-load verification uses a different redistribution")
    return candidate["motion"]


def metrics(history, peak, chambers=("front", "aft")):
    """Use the full time series including ramp and identify each extremum separately."""
    h = history
    s = int(np.argmax(h["cell_stress_Pa"]))
    if (
        len(h) != peak["accepted_steps"]
        or s + 1 != peak["stress_step"]
        or h["stress_cell_id"][s] != peak["stress_cell_id"]
        or h["stress_gauss"][s] != peak["stress_gauss"]
        or not np.isclose(h["cell_stress_Pa"][s], peak["peak_stress_Pa"], rtol=2e-12, atol=0)
    ):
        raise ValueError("history does not reproduce the accepted peak")
    powers = {k: h[k + "_work_J"] for k in (*chambers, "outer")}
    work_defect = h["work_J"] - sum(powers.values())
    if not np.allclose(work_defect, 0, rtol=0, atol=1e-12):
        raise ValueError("work from the fluid regions does not sum to solid work")
    tip = h["tip_z_m"]
    m = int(abs(tip).argmax())
    g = int(h["min_separation_ratio"].argmin())
    return dict(
        peak_stress_s=h["time_s"][s],
        peak_tip_step=m + 1,
        peak_tip_s=h["time_s"][m],
        least_gap_step=g + 1,
        least_gap_s=h["time_s"][g],
        late_tip_std_m=np.std(tip[len(h) // 2 :]),
        max_work_split_error_J=abs(work_defect).max(),
        net_work_J={k: p.sum() for k, p in powers.items()},
        absolute_work_J={k: abs(p).sum() for k, p in powers.items()},
    )


def trace(h):
    fields = (
        "step",
        "time_s",
        "tip_z_m",
        "cell_stress_Pa",
        "min_separation_ratio",
        "lift_N",
        "front_mean_Pa",
        "aft_mean_Pa",
    )
    # Always include the extrema and both ends of each history.
    ii = np.linspace(0, len(h) - 1, min(801, len(h)), dtype=int)
    for k in fields:
        ii = np.union1d(ii, [h[k].argmin(), h[k].argmax()])
    return {k: h[k][ii] for k in fields}


def changes(v, base):
    measures = ("mass_kg", "first_mode_Hz", "peak_tip_m", "min_separation", "late_tip_std_m")
    out = {k: v[k] / base[k] - 1 for k in measures}
    out["peak_stress_Pa"] = v["peak"]["peak_stress_Pa"] / base["peak"]["peak_stress_Pa"] - 1
    return out


def coupled_histories(cfg, layouts):
    """Verify the same three physical regions and archive all native extrema."""
    rows, records, plots, shared = {}, {}, {}, {}
    for name, folder, layout in layouts:
        meta = read(folder, "metadata")
        for k in COMMON:
            if meta[k] != shared.setdefault(k, meta[k]):
                raise ValueError("changed fluid or solid setting " + k)
        result, h, _, _ = inspect(folder, cfg, layout)
        if (
            set(result["chambers"]) != {"front", "aft"}
            or any(not j["impulse_reconstructed"] for j in result["chambers"].values())
            or any(p["time_scheme"] != "impulse" for p in meta["pockets"].values())
        ):
            raise ValueError("missing independently stepped chamber impulses")
        result.update(metrics(h, result["peak"]))
        result["folder"] = folder.name
        result["summary_sha256"] = sha256(folder / "summary.json")
        result["metadata_sha256"] = sha256(folder / "metadata.json")
        result["envelope_sha256"] = sha256(folder / "envelope.npz")
        rows[name] = result
        plots[name] = trace(h)
        records[name] = h
    return rows, records, plots, shared


def analyze(baseline, search, automatic, design, flow, dry=None):
    cfg = dict(cases(extended=True, impulse=True))["impulse-long"]
    seed, _ = selection(search, baseline)
    study = read(design, "summary")["study"]
    verify_source(design, study, (baseline, automatic))
    if study["seed_binary_sha256"] != sha256(seed / "binary.npz"):
        raise ValueError("search and seed differ")
    motion = match_motion(json.loads(dry.read_text()), study) if dry else None
    rows, records, plots, shared = coupled_histories(
        cfg,
        [
            ("initial", baseline, None),
            ("automatic", automatic, seed),
            ("repair", flow, design),
        ],
    )
    for key, tag in [("automatic", "initial"), ("repair", "final")]:
        if not np.isclose(rows[key]["mass_kg"], study[tag + "_mass_kg"], rtol=1e-10, atol=0):
            raise ValueError("physical mass differs from the redistribution")
    return dict(
        gap_target=study["controls"]["min_gap"],
        gap_met=rows["repair"]["min_separation"] >= study["controls"]["min_gap"],
        runs=rows,
        traces=plots,
        common=shared,
        dry=motion,
        change=study["change"],
        cut_binary_sha256=study["cut_binary_sha256"],
        seed_binary_sha256=study["seed_binary_sha256"],
        changes={k: changes(rows["repair"], rows[k]) for k in ("initial", "automatic")},
        differences={k: compare(records["repair"], records[k]) for k in ("initial", "automatic")},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "search", "automatic", "design", "flow"):
        p.add_argument(name, type=Path)
    p.add_argument("--dry", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = vars(p.parse_args())
    out = args.pop("out")
    if out.exists():
        p.error("choose a new output path")
    save_json(out, analyze(**args))


if __name__ == "__main__":
    main()
