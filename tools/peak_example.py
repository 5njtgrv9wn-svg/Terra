"""Inspect two measured peak structural states without compiling or running ASTRA."""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np

from terra.output import sha256
from terra.viewer import model, write_models

ROOT = Path(__file__).resolve().parents[1] / "docs" / "studies"
DEFAULT = ROOT / "wing-peaks.json"
SPECIMENS = {
    "clean-harmonic-n24-full": "A · Vibration cut",
    "clean-stress-n24-full": "B · Stress cut",
}
SERIES = ["Peak stress at each step", "Tip displacement", "Lift coefficient", "Root bending moment"]


def pack(root, audit):
    """Read only the exact trajectories identified by the all-step comparison."""
    result = {}
    for key, title in SPECIMENS.items():
        ref = audit[key]
        path = root / ref["monitored"]
        identifiers = {k: sha256(path / k) for k in ref["sha256"]}
        if identifiers != ref["sha256"]:
            raise ValueError(f"source does not match the stress study for {key}")
        display = model(path, at_peak=True, section_forces=True)
        by_title = {r["title"]: r for r in display["series"]}
        display["series"] = [by_title[k] for k in SERIES]
        display["name"] = title
        result[key] = dict(source_sha256=identifiers, display=display)
    return result


def values(d):
    raw = zlib.decompress(base64.b64decode(d["z"], validate=True))
    return np.frombuffer(raw, "<" + d["type"] + "4").reshape(d["shape"])


def checked(data, audit):
    if set(data) != set(SPECIMENS):
        raise ValueError("include exactly both archived wing cuts")
    models = []
    for key, title in SPECIMENS.items():
        ref = audit[key]
        d = data[key]
        m = d["display"]
        e = m["peakState"]
        stress = values(m["fields"][0]["values"])
        original = values(m["originalCells"])
        ix = int(stress.argmax())
        cells = values(m["cells"])
        selected = values(m["points"])[cells[ix]].mean(axis=0)
        if (
            ref["sha256"] != d["source_sha256"]
            or m["name"] != title
            or "flow" in m
            or [s["title"] for s in m["series"]] != SERIES
            or e["stress_step"] != ref["peak_step"]
            or e["stress_gauss"] != ref["peak_gauss"]
            or e["peak_stress_Pa"] != ref["peak_Pa"]
            or e["accepted_steps"] != ref["verified_samples"]
            or len(m["times"]) != 1
            or not np.isclose(m["times"][0], 1e3 * ref["dt_s"] * ref["peak_step"], rtol=1e-12)
            or original[ix] != ref["peak_cell_id"]
            or e["stress_cell_id"] != original[ix]
            or not np.allclose(selected, ref["peak_cell_center_m"], atol=2e-8, rtol=1e-6)
            or stress.shape != (1, len(cells))
            or stress.max() != np.float32(ref["peak_Pa"])
            or np.any(~np.isfinite(stress))
        ):
            raise ValueError(f"inconsistent peak record for {key}")
        models.append(m)
    return models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new standalone viewer page")
    p.add_argument("--archive", type=Path, default=DEFAULT, help="JSON display archive")
    p.add_argument("--audit", type=Path, default=ROOT / "manifold-envelope.json")
    p.add_argument("--pack", type=Path, help="regenerate a new archive from a directory of runs")
    args = p.parse_args()
    audit = json.loads(args.audit.read_text())["runs"]
    if args.pack:
        data = pack(args.pack, audit)
        checked(data, audit)
        with args.archive.open("x", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    models = checked(json.loads(args.archive.read_text()), audit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_models(models, args.out)


if __name__ == "__main__":
    main()
