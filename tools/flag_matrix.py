"""Write the inputs for the Turek–Hron study. Does not run the simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = dict(
    kind="flag",
    elements=[112, 6],
    body="finite",
    lattice_speed=0.04,
    blocks=60,
    block_s=0.5,
    ramp_s=2.0,
    spinup_s=4.0,
    relaxation=0.5,
    threads=4,
    ib_iterations=6,
    correct_pressure=True,
)


def matrix(levels, threads=4):
    """Keep the physical time and structure fixed when changing the lattice."""
    for n in levels:
        if n <= 0 or n % 10:
            raise ValueError("use a positive multiple of 10 per cylinder diameter")
        base = dict(BASE, cells_per_diameter=n, threads=threads)
        for length in ("", "-long"):
            case = dict(base)
            if length:
                case.update(blocks=80, block_s=1.0, ramp_s=15.0, spinup_s=25.0)
            for name, choices in (
                ("finite", {}),
                ("rigid", dict(body="rigid")),
                ("linear", dict(body="linear")),
                ("finite-ib", dict(ib_iterations=16)),
                ("finite-refined", dict(elements=[168, 10])),
                ("finite-uncorrected", dict(correct_pressure=False)),
            ):
                for suffix, speed in (("", 0.04), ("-half-dt", 0.02)):
                    yield (
                        f"flag-{name}{suffix}-{n}{length}",
                        dict(case, lattice_speed=speed, **choices),
                    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new case directory")
    p.add_argument("--levels", type=int, nargs="+", default=[20, 40])
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    for name, case in matrix(args.levels, args.threads):
        (args.out / (name + ".json")).write_text(json.dumps(case, indent=2) + "\n")


if __name__ == "__main__":
    main()
