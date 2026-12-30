"""Compare two audited chamber pairs on a common startup interval."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from terra.output import numeric_history, save_json, sha256
from tools.trapped_feedback import read


def refined(case, steps=16000, snapshots=17):
    """Double the inner spatial sampling and halve dt, keeping ramp duration."""
    cfg = deepcopy(case)
    cfg.update(
        steps=steps,
        snapshots=snapshots,
        lattice_speed=case["lattice_speed"] / 2,
        ramp_steps=case["ramp_steps"] * 2,
    )
    for spec in cfg["pockets"]:
        if "lattice" in spec:
            spec["lattice"]["padding"] = 5
    return cfg


def validate(coarse, fine):
    """Require the exact stored solid, physical properties and five additional regions."""
    key = "settings"
    new = fine[key]
    if (
        refined(coarse[key], new["steps"], new["snapshots"]) != new
        or sorted(coarse["trapped"]) != sorted(fine["trapped"])
        or not coarse["trapped"]
        or coarse["filled_source_sha256"] != fine["filled_source_sha256"]
        or coarse["common"] != dict(fine["common"], lattice_dt_s=2 * fine["common"]["lattice_dt_s"])
    ):
        raise ValueError("mismatched refinement geometry, solver settings or clock")
    n = min(2 * coarse[key]["steps"], new["steps"])
    if n < 2 or n % 2:
        raise ValueError("need a shared complete time interval")
    return n // 2


def checked(folder, record, name):
    row = record["runs"][name]
    for file in ("history.csv", "metadata.json", "case.json", "envelope.npz"):
        if row[Path(file).stem + "_sha256"] != sha256(folder / file):
            raise ValueError(f"{name} {file} differs from audited record")
    meta = read(folder, "metadata")
    if meta["lattice_dt_s"] != record["common"]["lattice_dt_s"]:
        raise ValueError("inconsistent archived clock")
    grids = {
        k: dict(
            dx_m=meta["pockets"][k]["astra"]["dx"],
            initial_active_sites=meta["pockets"][k]["active_sites"],
        )
        for k in ("front", "aft")
    }
    h = numeric_history(folder / "history.csv")
    if not np.array_equal(h["step"], np.arange(1, row["steps"] + 1)) or not np.allclose(
        h["time_s"], meta["lattice_dt_s"] * h["step"], rtol=1e-12, atol=0
    ):
        raise ValueError("inconsistent history")
    return h, grids


def competitors(folder, peak, shape, n, count=5):
    """Compare stresses at one instant and each element's own maximum separately."""
    with np.load(folder / "envelope.npz") as d:
        ids = d["cell_ids"]
        stress = d["critical_peak_von_mises"]
        maxima = d["max_stress_Pa"]
        steps = d["step_at_max"]
        step = int(d["critical_step"])
        if (
            not 1 <= step <= n
            or step != peak["step"]
            or ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind not in "iu"
            or np.unique(ids).size != ids.size
            or np.any((ids < 0) | (ids >= np.prod(shape)))
            or any(
                v.shape != ids.shape or not np.isfinite(v).all() for v in (stress, maxima, steps)
            )
            or np.any(stress < 0)
            or np.any(maxima < stress)
            or not np.isclose(stress.max(), peak["peak_stress_Pa"], rtol=1e-12, atol=0)
            or stress.max() != maxima.max()
            or int(ids[stress.argmax()]) != peak["stress_cell_id"]
            or int(d["critical_cell_id"]) != peak["stress_cell_id"]
        ):
            raise ValueError("critical envelope does not match the shared history")

        def describe(v):
            out = []
            for i in np.argsort(-v, kind="stable")[:count]:
                if not 1 <= steps[i] <= n:
                    raise ValueError("competitor peaked outside the shared interval")
                out.append(
                    dict(
                        id=int(ids[i]),
                        index=list(map(int, np.unravel_index(ids[i], shape))),
                        simultaneous_Pa=float(stress[i]),
                        own_maximum_Pa=float(maxima[i]),
                        own_step=int(steps[i]),
                    )
                )
            return out

        return dict(at_critical_step=describe(stress), by_own_maximum=describe(maxima))


def trace(h):
    """Retain the extrema in each short block for plotting."""
    indices = {0, len(h) - 1}
    fields = ("time_s", "cell_stress_Pa", "tip_z_m")
    for block in np.array_split(np.arange(len(h)), min(240, len(h))):
        for k in fields[1:]:
            indices.update((block[h[k][block].argmin()], block[h[k][block].argmax()]))
    return {k: h[k][sorted(indices)].tolist() for k in fields}


def maxima(h, gas):
    i = h["cell_stress_Pa"].argmax()
    k = abs(h["tip_z_m"]).argmax()
    return dict(
        step=int(i) + 1,
        peak_stress_Pa=h["cell_stress_Pa"][i],
        stress_cell_id=int(h["stress_cell_id"][i]),
        peak_stress_s=h["time_s"][i],
        peak_tip_m=abs(h["tip_z_m"][k]),
        peak_tip_s=h["time_s"][k],
        min_separation=h["min_separation_ratio"].min(),
        max_ratio=h["ratio"].max(),
        pressure={
            label: dict(
                peak_mean_Pa=abs(h[label + "_mean_Pa"]).max(),
                peak_local_Pa=abs(h[label + "_peak_Pa"]).max(),
            )
            for label in gas
        },
    )


def difference(a, b):
    if len(b) != 2 * len(a) or not np.allclose(a["time_s"], b["time_s"][1::2], rtol=1e-12, atol=0):
        raise ValueError("expected clock-aligned histories")
    fields = ["cell_stress_Pa", "tip_z_m", "lift_N", "min_separation_ratio"]
    fields += [k for k in a.dtype.names if k.endswith(("_mean_Pa", "_peak_Pa"))]
    result = {}
    for k in fields:
        first = a[k]
        delta = b[k][1::2] - first
        den = np.linalg.norm(first)
        result[k] = dict(
            max_abs=abs(delta).max(),
            rms=np.sqrt(np.mean(delta**2)),
            relative_l2=np.linalg.norm(delta) / den if den else None,
        )
    return result


def compare(coarse, fine, root, names):
    n = validate(coarse, fine)
    result = {}
    gas = list(coarse["trapped"])
    for case in ("dry", "filled"):
        a, left = checked(root / names[case][0], coarse, case)
        b, right = checked(root / names[case][1], fine, case)
        for k in left:
            if left[k]["dx_m"] != 2 * right[k]["dx_m"]:
                raise ValueError("expected half-size interior fluid cells")
        a, b = a[:n], b[: 2 * n]
        labels = gas if case == "filled" else []
        result[case] = dict(
            original=maxima(a, labels),
            refined=maxima(b, labels),
            difference=difference(a, b),
            grids=dict(original=left, refined=right),
        )
        for level, folder, h in zip(("original", "refined"), names[case], (a, b)):
            peak = result[case][level]
            peak["competitors"] = competitors(
                root / folder, peak, coarse["settings"]["shape"], len(h)
            )
            peak["trace"] = trace(h)
    effect = {
        key: {
            field: result["filled"][key][field] / result["dry"][key][field] - 1
            for field in ("peak_stress_Pa", "peak_tip_m", "min_separation")
        }
        for key in ("original", "refined")
    }
    return dict(
        pairs=result,
        changes_from_air=effect,
        unresolved_modes={
            key: {k: v["modes_above_nyquist"] for k, v in record["trapped"].items()}
            for key, record in zip(("original", "refined"), (coarse, fine))
        },
        identities={
            k: {
                name: {field: value for field, value in row.items() if field.endswith("_sha256")}
                for name, row in record["runs"].items()
            }
            for k, record in zip(("original", "refined"), (coarse, fine))
        },
        coarse_points=n,
        duration_s=n * coarse["common"]["lattice_dt_s"],
        time_steps_s=[x["common"]["lattice_dt_s"] for x in (coarse, fine)],
        design_sha256=coarse["common"]["design_sha256"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    p.add_argument("fine", type=Path)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--dry", nargs=2, default=["sealed-repair-six-flow", "dry-s6-half"])
    p.add_argument("--filled", nargs=2, default=["gas-s6-flow", "gas-s6-half"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new output path")
    result = compare(
        json.loads(a.coarse.read_text()),
        json.loads(a.fine.read_text()),
        a.runs,
        dict(dry=a.dry, filled=a.filled),
    )
    result.update(coarse_sha256=sha256(a.coarse), fine_sha256=sha256(a.fine))
    save_json(a.out, result)


if __name__ == "__main__":
    main()
