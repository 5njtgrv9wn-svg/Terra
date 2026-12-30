"""Prepare strict and, after eligible failures, retry inputs for spring-mounted cuts.

The same fixture, measured section basis, gust in m/s and observation time
are used throughout each comparison. No solver starts from this module.
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from terra.cli import read_case
from terra.output import save_json
from terra.wing import WingCase
from tools.replay_events import prepare
from tools.wing_matrix import variant

BASE = Path(__file__).resolve().parents[1] / "cases" / "wing-springs-cut.json"
NAMES = ("full", "harmonic", "stress")


def case(level, speed, threads=1):
    config = variant(read_case(BASE), n=level, speed=float(speed), threads=threads)
    c = WingCase(**{k: v for k, v in config.items() if k != "kind"})
    if (
        c.mount["mass_reference"] != "uncut"
        or c.wall != "sharp"
        or c.link_retry
        or c.displaced_mass
        or c.alpha_deg != 0
        or c.dt * c.steps < 0.75
    ):
        raise ValueError("expected strict, sharp, zero-incidence mounted specimens")
    return config


def run_name(name, level, speed):
    if name not in NAMES:
        raise ValueError("unknown specimen")
    return f"replay-springs-{name}-{speed:g}-{level}"


def commands(out, runs, designs, levels, speeds, threads, retries=False):
    out.mkdir(parents=True, exist_ok=False)
    for level in levels:
        for speed in speeds:
            config = case(level, speed, threads)
            for name in NAMES:
                label = run_name(name, level, speed)
                folder = runs / label
                design = ["--design", str(designs / name)] if name != "full" else []
                if retries:
                    replay = prepare(out, runs, folder, config, design)
                    if replay:
                        yield replay
                    continue
                for run, cfg in [
                    (f"pilot-{label}", dict(config, steps=240, snapshots=3)),
                    (label, config),
                ]:
                    dest = out / (run + ".json")
                    if dest.exists():
                        raise ValueError("duplicate grid or speed")
                    save_json(dest, cfg)
                    if run == label:
                        yield shlex.join(
                            [
                                "terra",
                                "estimate",
                                str(dest),
                                "--pilot",
                                str(runs / ("pilot-" + run)),
                            ]
                        )
                    yield shlex.join(["terra", "run", str(dest), *design, "--out", str(runs / run)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--designs", type=Path, default=Path("runs/recovered-geometry"))
    p.add_argument("--levels", type=int, nargs="+", default=[16, 24])
    p.add_argument("--speeds", type=float, nargs="+", default=[6, 9])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--retries", action="store_true")
    args = p.parse_args()
    for line in commands(**vars(args)):
        print(line)


if __name__ == "__main__":
    main()
