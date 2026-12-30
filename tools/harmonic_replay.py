"""Post hoc prescribed section runs at two measured 3-D phasors and their native amplitudes."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from terra.output import save_json, sha256
from tools.grid_phase import CHORD, close, read_json
from tools.harmonic_section import METHODS, MOTIONS, B, Experiment, run
from tools.harmonic_transfer import column


@dataclass(frozen=True)
class Replay(Experiment):
    heave_sine: float = 0.0
    heave_cosine: float = 0.0
    prefix: str = ""


def replays(source):
    records = [r for r in source["records"] if (r["n"], r["speed"]) == (24, 9)]
    if sorted(r["wall"] for r in records) != ["diffuse", "sharp"]:
        raise ValueError("need both archived 24/c 9 m/s wing orbits")
    cases = {}
    for r in records:
        origin = r["wall"]
        a = r["fit"]
        h = a["heave_per_pitch"]
        for wall in METHODS:
            name = f"wing-{origin}-section-{wall}"
            test = Replay(
                n=24,
                speed=9,
                method=wall,
                motion=f"wing-{origin}",
                amplitude=a["amplitude"][1],
                heave_sine=h["real"],
                heave_cosine=h["imag"],
                prefix=r["history_prefix_sha256"],
            )
            dt = 0.06 * CHORD / (test.n * test.speed)
            close(1 / (dt * test.period), a["frequency_Hz"], "replay frequency")
            close(
                test.amplitude * abs(complex(h["real"], h["imag"])),
                a["amplitude"][0],
                "replay heave amplitude",
            )
            cases[name] = test, r
    return cases


@contextmanager
def carrier(test):
    """Register one carrier for the serial driver, retaining its original trajectory code."""
    if test.motion in MOTIONS:
        raise ValueError("replay motion already registered")
    MOTIONS[test.motion] = (complex(test.heave_sine, test.heave_cosine), 1.0)
    try:
        yield
    finally:
        del MOTIONS[test.motion]


def audit(path, archived, orbits):
    source, primary = read_json(orbits), read_json(archived)
    if source["transfer_sha256"] != sha256(archived):
        raise ValueError("offline projection differs from the primary transfer study")
    records = []
    for name, (experiment, wing) in replays(source).items():
        with carrier(experiment):
            report, _, _, _ = column(path / name, experiment, primary["sources"])
        projected = wing["fit"]["projected_work"][experiment.method]
        records.append(
            dict(
                orbit=wing["wall"],
                section=experiment.method,
                source_prefix=experiment.prefix,
                heave_m=B * wing["fit"]["amplitude"][0],
                pitch_rad=experiment.amplitude,
                pitch_deg=wing["fit"]["pitch_amplitude_deg"],
                heave_per_pitch=wing["fit"]["heave_per_pitch"],
                projected=projected,
                measured=report["work"],
                measured_minus_projected=report["work"] - projected,
                record=report,
            )
        )
    return dict(
        primary_sha256=sha256(archived),
        orbits_sha256=sha256(orbits),
        driver_sha256=sha256(__file__),
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", help="new individual replay, otherwise list available cases")
    mode.add_argument("--audit", type=Path, help="folder with completed replay histories")
    default = Path(__file__).resolve().parents[1] / "docs/studies"
    parser.add_argument("--primary", type=Path, default=default / "harmonic-section.json")
    parser.add_argument("--orbits", type=Path, default=default / "harmonic-orbits.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tests = replays(read_json(args.orbits))
    if (args.run or args.audit) and not args.out:
        parser.error("--run and --audit require --out")
    if args.run:
        if args.run not in tests:
            parser.error("unknown orbit replay")
        test, _ = tests[args.run]
        with carrier(test):
            run(test, args.out / args.run)
    elif args.audit:
        save_json(args.out, audit(args.audit, args.primary, args.orbits))
    else:
        print("\n".join(tests))


if __name__ == "__main__":
    main()
