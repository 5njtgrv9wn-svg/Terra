"""Terra command line. Nothing is run at import time."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .output import Run, _json, save_json


def _reject_constant(x):
    raise ValueError(f"expected a finite number, got {x}")


def _no_duplicates(items):
    data = dict(items)
    if len(items) != len(data):
        raise ValueError("repeated JSON key")
    return data


def read_case(path):
    config = json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_no_duplicates,
    )
    if not isinstance(config, dict) or "kind" not in config:
        raise ValueError("expected a JSON case object with kind")
    return config


def execute(config, out, *, restart=None, source=None, design=None, seed=None):
    from .crossflow import run_crossflow
    from .design import bracket_design, sleeve_design, wing_design
    from .fixed import run_fixed
    from .sandwich import sandwich
    from .shear import coupled_shear
    from .statics import run_static
    from .tube import run_tube
    from .wing import run_wing

    params = config.copy()
    kind = params.pop("kind")
    if kind == "vortex" and "design" in params:
        raise ValueError("pass a physical design folder through --design")
    if restart is not None and kind not in ("wing", "beam-wing", "flag-dynamic"):
        raise ValueError("only wing, beam-wing and flag-dynamic cases accept --restart")
    if design is not None and kind not in ("wing", "vortex"):
        raise ValueError("only wing cases and finite-wing vortex models accept --design")
    if source is not None and kind not in (
        "solid",
        "solid-design",
        "wing-design",
        "wing-evolution",
        "wing-reshape",
    ):
        raise ValueError("this case does not accept --source")
    if seed is not None and kind not in ("bracket", "solid-design", "sleeve-design", "wing-design"):
        raise ValueError("only design cases accept --seed")
    with Run(out, config) as run:
        if kind == "wing-evolution":
            from .evolve import evolve

            summary = evolve(run, source=source, **params)
        elif kind == "wing-reshape":
            from .reshape import reshape

            summary = reshape(run, source=source, **params)
        elif kind == "solid":
            summary = run_static(run, source=source, **params)
        elif kind == "solid-design":
            from .custom_design import solid_design

            summary = solid_design(run, source=source, seed=seed, **params)
        elif kind == "bracket":
            summary = bracket_design(run, seed=seed, **params)
        elif kind == "sleeve-design":
            summary = sleeve_design(run, seed=seed, **params)
        elif kind == "wing-design":
            if source is None:
                raise ValueError("wing-design requires --source path/to/completed/wing")
            summary = wing_design(run, source, seed=seed, **params)
        elif kind == "tube":
            summary = run_tube(params, run)
        elif kind == "crossflow":
            summary = run_crossflow(params, run)
        elif kind == "vortex":
            from .vortex import run_vortex

            summary = run_vortex(run, design=design, **params)
        elif kind == "flag":
            from .flag import run_flag

            summary = run_flag(run, **params)
        elif kind == "flag-dynamic":
            from .flag_dynamic import run_flag_dynamic

            summary = run_flag_dynamic(run, restart=restart, **params)
        elif kind == "wing":
            summary = run_wing(params, run, restart=restart, design=design)
        elif kind == "beam-wing":
            from .beam_wing import run_beam_wing

            summary = run_beam_wing(params, run, restart=restart)
        elif kind == "blade":
            from .blade import run_blade

            summary = run_blade(params, run)
        elif kind == "plunge":
            from .plunge import run_plunge

            summary = run_plunge(params, run)
        elif kind == "square-flag":
            from .square_flag import run_square_flag

            summary = run_square_flag(params, run)
        elif kind == "hydrofoil":
            from .hydrofoil import run_hydrofoil

            summary = run_hydrofoil(params, run)
        elif kind == "pitch":
            from .pitch import run_pitch

            summary = run_pitch(params, run)
        elif kind == "rigid-wing":
            summary = run_fixed(params, run)
        elif kind == "shear":
            summary = coupled_shear(run=run, **params)
        elif kind == "sandwich":
            summary = sandwich(run=run, **params)
        else:
            raise ValueError(f"unrecognized case kind {kind!r}")
        save_json(run.path / "summary.json", summary)
    return summary


def parser():
    command = argparse.ArgumentParser(
        prog="terra", description="Terra solid mechanics and FSI in SI"
    )
    sub = command.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="solve a JSON case")
    p.add_argument("case", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument("--source", type=Path, help="solid input NPZ or initial wing loading run")
    p.add_argument("--design", type=Path, help="wing-design run with a retained binary mesh")
    p.add_argument("--seed", type=Path, help="resume a design from its previous material fractions")
    p.add_argument(
        "--restart", type=Path, help="restart directory with matching flow and solid states"
    )
    p = sub.add_parser("fill", help="fill extra sealed voids of a wing cut with acoustic gas")
    p.add_argument("case", type=Path, help="clamped wing JSON case with declared chambers")
    p.add_argument("--design", type=Path, required=True, help="completed physical wing cut")
    p.add_argument("--out", type=Path, required=True, help="new wing JSON file for this cut")
    p.add_argument("--rho", type=float, default=1.2, help="gas density in kg/m³")
    p.add_argument("--sound", type=float, default=343.0, help="sound speed in m/s")
    p.add_argument("--pressure", type=float, default=0.0, help="initial gauge pressure in Pa")
    p = sub.add_parser(
        "reshape", help="move the wetted wing skin at constant dry mass and repeat coupled flow"
    )
    p.add_argument("wing", type=Path, help="clamped elastic wing JSON case")
    p.add_argument("design", type=Path, help="wing-shape controls JSON")
    p.add_argument("--cycles", type=int, required=True, help="maximum accepted thickness changes")
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument("--source", type=Path, help="completed full wing run to reuse at cycle zero")
    p = sub.add_parser("evolve", help="repeat a wing design and full coupled flow reanalysis")
    p.add_argument("wing", type=Path, help="clamped wing JSON case")
    p.add_argument("design", type=Path, help="wing-design JSON case")
    p.add_argument("--cycles", type=int, required=True, help="number of design and flow repeats")
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument("--source", type=Path, help="completed full wing run to reuse at cycle zero")
    p.add_argument(
        "--min-separation",
        type=float,
        help="before reanalysis, screen static gaps against this fraction of rest [0,1]",
    )
    p.add_argument(
        "--screen-pressure-pa",
        type=float,
        help="enable clearance screening with this positive uniform pressure in Pa",
    )
    p = sub.add_parser("materials", help="find materials or inspect properties and sources")
    p.add_argument("query", nargs="?", default="")
    p.add_argument("--show", metavar="ID", help="print full SI record and provenance")
    p.add_argument("--json", action="store_true", help="print all matching records as JSON")
    p.add_argument(
        "--crystals",
        action="store_true",
        help="search separate zero-temperature DFT estimates only",
    )
    p = sub.add_parser("estimate", help="estimate grid, duration and storage for flow cases")
    p.add_argument("case", type=Path)
    p.add_argument(
        "--pilot", type=Path, help="completed run of the same grid to estimate wall time"
    )
    p = sub.add_parser("screen", help="zero-incidence aeroelastic sweep of a modal wing")
    p.add_argument("case", type=Path)
    p.add_argument("--design", type=Path, help="wing-design run with a retained binary mesh")
    p.add_argument("--min-speed", type=float, default=0.1, metavar="M/S")
    p.add_argument("--max-speed", type=float, default=30.0, metavar="M/S")
    p.add_argument("--samples", type=int, default=160)
    p.add_argument("--out", type=Path, help="new JSON file")
    p = sub.add_parser("validate", help="run quantitative comparison studies")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--strict",
        action="store_true",
        help="exit with code 2 if any numerical check misses its limit",
    )
    p.add_argument("--agard", action="store_true", help="add the AGARD 445.6 structural comparison")
    p.add_argument(
        "--astra", action="store_true", help="add coupled one- and two-fluid shear studies"
    )
    p = sub.add_parser("view", help="make a standalone interactive result viewer")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument(
        "--section-forces",
        action="store_true",
        help="add signed shear, bending and torsion fields on clamped linear wings",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--at-peak",
        action="store_true",
        help="inspect the simultaneous wing state with the highest stress (requires track_extrema)",
    )
    p = sub.add_parser("wake", help="measure spanwise variation in a three-dimensional wake")
    p.add_argument("folder", type=Path)
    p.add_argument("--after", type=float)
    p.add_argument("--out", type=Path)
    p = sub.add_parser(
        "sweep", help="compare mounted-wing pitch or cantilever growth at matched speeds"
    )
    p.add_argument("folders", nargs="+", type=Path)
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--after", type=float, help="first analysis time in seconds (default 0.3)")
    timing.add_argument(
        "--starts",
        type=float,
        nargs=3,
        metavar=("T1", "T2", "T3"),
        help="three increasing analysis starts in seconds for beam-wing runs",
    )
    p.add_argument("--out", type=Path)
    p = sub.add_parser("response", help="measure the late-time response of an LES wing")
    p.add_argument("folder", type=Path)
    p.add_argument("--after", type=float, help="start of the analysis window in seconds")
    p.add_argument("--out", type=Path)
    p = sub.add_parser(
        "loads", help="locate strain energy and high stress in a completed solid run"
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--first-step", type=int, default=0)
    p.add_argument(
        "--all-steps",
        action="store_true",
        help="read a wing envelope across every accepted endpoint",
    )
    p.add_argument(
        "--modes", action="store_true", help="also check modal static work for a clamped wing"
    )
    p.add_argument("--out", type=Path)
    p = sub.add_parser(
        "sections", help="recover spanwise wing resultants and check outboard force balance"
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--step", type=int, help="saved step (default: peak saved elastic root bending)")
    p.add_argument(
        "--station", type=int, default=0, help="span index for individual element contributions"
    )
    p.add_argument("--out", type=Path)
    p = sub.add_parser(
        "ply", help="resolve wing stresses, strains and elastic energy by layer and material"
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--step", type=int, help="saved physical step, defaults to the last frame")
    p.add_argument("--out", type=Path)
    return command


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.cmd == "materials":
            from .materials import get_crystal, get_material, search, search_crystals

            lookup, find = (
                (get_crystal, search_crystals) if args.crystals else (get_material, search)
            )
            if args.show:
                result = lookup(args.show).as_dict()
            elif args.json:
                result = [m.as_dict() for m in find(args.query)]
            else:
                for m in find(args.query):
                    print(f"{m.id:26} {m.model:12} {m.density:8.1f} kg/m³   {m.name} [{m.basis}]")
                return 0
        elif args.cmd == "estimate":
            from .study import estimate

            result = estimate(read_case(args.case), args.pilot)
        elif args.cmd == "screen":
            from .study import screen

            result = screen(
                read_case(args.case),
                args.min_speed,
                args.max_speed,
                args.samples,
                design=args.design,
            )
        elif args.cmd == "fill":
            from .trapped import fill_case

            result = fill_case(
                read_case(args.case),
                args.design,
                rho=args.rho,
                sound=args.sound,
                pressure=args.pressure,
            )
            payload = json.dumps(result, indent=2, allow_nan=False, default=_json)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(payload + "\n")
            print(args.out)
            return 0
        elif args.cmd == "reshape":
            config = dict(
                kind="wing-reshape",
                wing=read_case(args.wing),
                design=read_case(args.design),
                cycles=args.cycles,
            )
            result = execute(config, args.out, source=args.source)
        elif args.cmd == "evolve":
            config = dict(
                kind="wing-evolution",
                wing=read_case(args.wing),
                design=read_case(args.design),
                cycles=args.cycles,
            )
            if args.min_separation is not None:
                config["min_separation"] = args.min_separation
            if args.screen_pressure_pa is not None:
                config["screen_pressure_Pa"] = args.screen_pressure_pa
            result = execute(config, args.out, source=args.source)
        elif args.cmd == "run":
            result = execute(
                read_case(args.case),
                args.out,
                restart=args.restart,
                source=args.source,
                design=args.design,
                seed=args.seed,
            )
        elif args.cmd == "validate":
            from .assessment import write as write_assessment
            from .benchmark import benchmark
            from .sandwich import sandwich
            from .shear import coupled_shear

            with Run(args.out, dict(kind="validation", agard=args.agard, astra=args.astra)) as run:
                result = benchmark(agard=args.agard)
                if args.astra:
                    from .wing import _astra_sources, astra_module

                    run.metadata["astra_sha256"] = _astra_sources(astra_module())
                    result["shear"] = [coupled_shear(n) for n in (16, 32, 64)]
                    result["sandwich"] = [sandwich(n) for n in (8, 12, 16)]
                save_json(run.path / "comparisons.json", result)
                passed = write_assessment(run.path)
                print(run.path / "comparisons.json")
                if not passed:
                    print(
                        f"terra: numerical checks missed their limits. See {run.path / 'report.md'}",
                        file=sys.stderr,
                    )
                return 2 if args.strict and not passed else 0
        elif args.cmd == "view":
            from .viewer import write_viewer

            write_viewer(
                args.runs, args.out, section_forces=args.section_forces, at_peak=args.at_peak
            )
            print(args.out)
            return 0
        elif args.cmd == "wake":
            from .wake import analyze_wake

            result = analyze_wake(args.folder, after=args.after)
        elif args.cmd == "sweep":
            from .sweep import sweep

            result = sweep(args.folders, after=args.after, starts=args.starts)
        elif args.cmd == "response":
            from .response import analyze

            result = analyze(args.folder, after=args.after)
        elif args.cmd == "loads":
            from .loads import load_path

            result = load_path(args.folder, args.first_step, args.modes, all_steps=args.all_steps)
        elif args.cmd == "sections":
            from .sections import report

            result = report(args.folder, step=args.step, station=args.station)
        elif args.cmd == "ply":
            from .ply import report

            result = report(args.folder, step=args.step)
        if args.cmd in ("screen", "sweep", "wake", "response", "loads", "ply", "sections"):
            if args.out:
                if args.out.exists():
                    raise FileExistsError(args.out)
                save_json(args.out, result)
        print(json.dumps(result, indent=2, allow_nan=False, default=_json))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ArithmeticError) as e:
        print(f"terra: {e}", file=sys.stderr)
        return 1
    return 0
