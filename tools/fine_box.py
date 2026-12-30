"""Make paired uniform and fixed-box ASTRA study inputs, without running a solver."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from terra.output import save_json
from terra.study import estimate


def candidates(cfg, *, threads=None, box=None, pilot=100):
    """Scale the study's physical extent to another chord resolution."""
    if cfg["kind"] not in ("wing", "rigid-wing", "pitch"):
        raise ValueError("select a wing, rigid-wing or pitch simulation")
    if cfg.get("fine_box") is not None:
        raise ValueError("start with a uniform input")
    n = cfg["cells_per_chord"]
    if box is None:
        clearance = list(cfg["clearance"])
        aspect = cfg["span_m"] / cfg["chord_m"]
        if clearance == [1.5, 3.5, 1.0, 1.5] and math.isclose(aspect, 2.0):
            prototype = ((10, 4, 8), (68, 58, 38))
        elif clearance == [2.5, 5.5, 1.75, 2.5] and math.isclose(aspect, 2.5):
            prototype = ((28, 16, 26), (80, 80, 54))
        else:
            raise ValueError("supply --box for this geometry")
        if n < 16 or cfg.get("periodic_span"):
            raise ValueError("supply --box for this discretization")
        box = [[2 * round(i * n / 32) for i in xyz] for xyz in prototype]
    if pilot < 2 or pilot > cfg["steps"]:
        raise ValueError("choose a pilot of at least two steps within the input duration")
    uniform = dict(cfg)
    if threads is not None:
        uniform["threads"] = threads
    refined = dict(uniform, fine_box=box)
    cases = dict(uniform=uniform, refined=refined)
    for name, full in list(cases.items()):
        test = dict(full, steps=pilot, snapshots=min(pilot, 3))
        if "checkpoint_every" in test:
            test["checkpoint_every"] = 0
        cases["pilot-" + name] = test
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--threads", type=int)
    p.add_argument("--box", nargs=6, type=int, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    p.add_argument("--pilot", type=int, default=100)
    args = p.parse_args()
    box = None if args.box is None else [args.box[:3], args.box[3:]]
    cases = candidates(
        json.loads(args.input.read_text()), threads=args.threads, box=box, pilot=args.pilot
    )
    # Validate layouts and inputs before creating any output files.
    costs = {k: estimate(q) for k, q in cases.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for label, case in cases.items():
        save_json(args.out / f"{label}.json", case)
        cost = costs[label]
        print(
            f"{label:14s} {cost['native_grid_bytes'] / 1e6:8.1f} MB {cost['lattice_updates']:16,d} nominal site updates"
        )
    print("Check clearance using the entire motion envelope, then time both pilots.")


if __name__ == "__main__":
    main()
