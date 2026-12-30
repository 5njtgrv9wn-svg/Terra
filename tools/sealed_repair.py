"""Dry post redistribution and verification on an already coupled sealed wing."""

import argparse
from pathlib import Path

from terra.output import save_json
from terra.sealed_repair import Controls, compare, motion, run_search


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="select a physical cut under archived loads")
    search.add_argument("baseline", type=Path, help="original uncut sealed wing history")
    probe = commands.add_parser("motion", help="verify the tip with prescribed load interpolation")
    sweep = commands.add_parser(
        "compare", help="combine dry reports and independent pressure controls"
    )
    sweep.add_argument(
        "--pair", action="append", nargs=2, metavar=("DESIGN", "MOTION"), required=True
    )
    sweep.add_argument("--out", type=Path, required=True, help="new combined study JSON")
    for p in search, probe, sweep:
        p.add_argument("seed", type=Path, help="physical wing design to improve")
        p.add_argument("source", type=Path, help="coupled run with this seed installed")
    search.add_argument("--check", action="append", type=Path, default=[], help="extra wing run")
    search.add_argument("--pressure-pa", type=float, default=Controls.pressure_Pa)
    search.add_argument("--min-gap", type=float, default=Controls.min_gap)
    search.add_argument("--max-increase", type=float, default=Controls.max_increase)
    search.add_argument("--span-radius", type=int, default=Controls.span_radius)
    search.add_argument("--finalists", type=int, default=Controls.finalists)
    search.add_argument(
        "--layers", type=int, choices=(6, 7), help="try example-specific front and aft layers"
    )
    search.add_argument("--out", type=Path, required=True, help="new design folder")
    probe.add_argument("design", type=Path, help="selected design folder")
    probe.add_argument("--out", type=Path, required=True, help="new combined study JSON")
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            parser.error("--out must be new")
        if args.command == "search":
            settings = Controls(
                args.pressure_pa, args.min_gap, args.max_increase, args.span_radius, args.finalists
            )
            study = run_search(
                args.baseline,
                args.seed,
                args.source,
                args.out,
                settings,
                checks=args.check,
                layers=args.layers,
            )
            print(f"Selected {study['selected_path']} from {study['trial_count']} trials")
            print(
                f"Dry mass {study['initial_mass_kg'] * 1e6:.3f} -> {study['final_mass_kg'] * 1e6:.3f} mg"
            )
            for h in study["histories"] + study["checks"]:
                print(
                    f"Static peak {h['seed']['peak_stress_Pa'] / 1000:.3f} -> {h['cut']['peak_stress_Pa'] / 1000:.3f} kPa"
                )
            print(f"Replay with --design {args.out}")
        elif args.command == "motion":
            study = motion(args.source, args.seed, args.design)
            save_json(args.out, study)
            for name in ("seed", "cut"):
                print(
                    name,
                    f"dry peak tip {study['motion'][name]['transient'][-1]['peak_tip_m'] * 1000:.5f} mm",
                )
        else:
            save_json(args.out, compare(args.source, args.seed, args.pair))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
