"""Finite-wing comparisons from the predeclared protocol in docs/vortex.md."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from terra.cli import execute, read_case
from terra.flutter import Strips
from terra.output import save_json
from terra.study import dry_model
from terra.vortex import FiniteWing, Planform

ROOT = Path(__file__).resolve().parents[1]
TABLE5 = {(6, 6): 164.5, (12, 6): 164.5, (18, 6): 164.5, (6, 12): 168.0, (6, 18): 169.0}


def sample(wing, speed, omega):
    p = wing.neutral(speed, omega)
    adj = [wing.pole(p.speed_m_s * f, p.omega_rad_s) for f in [0.99, 1.01]]
    g = wing.grid
    return dict(
        m=g.m,
        n=g.n,
        wake_chords=g.steps // g.m,
        mirror_root=g.mirror,
        coordinates=wing.r,
        **asdict(p),
        lower_growth_per_s=adj[0].growth_per_s,
        upper_growth_per_s=adj[1].growth_per_s,
        divergence_m_s=wing.divergence(),
    )


def large_span(m, depth, k):
    h, p = np.eye(2)
    span = 1e5
    s = Strips(b=1.0, a=-0.34, rho=1.0, M=np.eye(2), K=np.eye(2), H=[h], P=[p], weights=[span])
    grid = Planform(2.0, span, m, 1, depth, False)
    w = FiniteWing(grid, s, [h], [p], h, p)
    ref = (-s.dynamic_stiffness(1.0, k) + s.K - k * k * s.dry_M) / span
    actual = w.aero(1.0, 1j * k) / span
    steady = w.aero(1.0, 0.0) / span
    return dict(
        m=m,
        k=k,
        wake_chords=depth,
        lift_slope=-steady[0, 1],
        cp_over_c=0.33 + 0.5 * steady[1, 1] / steady[0, 1],
        complex_relative_norm=np.linalg.norm(actual - ref) / np.linalg.norm(ref),
    )


def comparisons():
    cases = []
    for m, n in TABLE5:
        row = sample(FiniteWing.goland(m, n), 165, 69)
        ref = TABLE5[(m, n)]
        row.update(reference_m_s=ref, deviation_percent=100 * (row["speed_m_s"] / ref - 1))
        cases.append(row)
    checks = [
        sample(FiniteWing.goland(m, n, L, mirror=mirror, count=b), 165, 69)
        for m, n, L, mirror, b in [
            (6, 18, 30, True, 4),
            (6, 18, 15, True, 6),
            (6, 18, 15, False, 4),
            (12, 18, 15, True, 4),
            (18, 18, 15, True, 4),
            (24, 18, 15, True, 4),
            (12, 24, 30, True, 6),
            (18, 36, 30, True, 6),
            (24, 36, 30, True, 6),
        ]
    ]
    wing = read_case(ROOT / "cases" / "wing-springs.json")
    _, modes, _, mass, y, _, _ = dry_model(wing)
    support = []
    for mirror in [False, True]:
        for m, n, L in [(4, 8, 15), (8, 16, 20), (12, 24, 30), (18, 36, 30)]:
            w = FiniteWing.from_sections(modes, y, m, n, L, mirror=mirror)
            support.append(sample(w, 11, 65))
    last = cases[-1]
    return dict(
        goland=cases,
        sensitivities=checks,
        comparison=dict(
            speed_5_percent=abs(last["deviation_percent"]) < 5,
            frequency_10_percent=abs(last["omega_rad_s"] / 69.0 - 1) < 0.1,
            root_and_direction=all(
                x["residual"] < 1e-8
                and x["lower_growth_per_s"] < 0 < x["upper_growth_per_s"]
                and x["speed_m_s"] < x["divergence_m_s"]
                for x in cases + checks + support
            ),
        ),
        classical=[
            large_span(m, L, 0.37)
            for m, L in [
                (2, 128),
                (4, 128),
                (8, 128),
                (16, 128),
                (32, 128),
                (64, 128),
                (32, 256),
                (32, 512),
            ]
        ],
        spring_wing=support,
        spring_mass_kg=mass,
    )


def release_cases():
    base = read_case(ROOT / "cases" / "goland.json")
    for speed in (155, "neutral", 180):
        yield "goland-" + str(speed), dict(base, speed_m_s=speed)
    finer = dict(base, panels=[18, 18], speed_m_s="neutral")
    yield "goland-fine", finer
    wing = read_case(ROOT / "cases" / "wing-springs.json")
    spring = dict(
        kind="vortex",
        panels=[8, 16],
        wake_chords=20,
        mirror_root=False,
        wing=wing,
        neutral_guess=[11, 65],
        duration_s=0.85,
        incidence_deg=0.005,
        snapshots=181,
    )
    for speed in (11.0, "neutral", 11.35):
        yield "finite-spring-" + str(speed), dict(spring, speed_m_s=speed)


def study(folder):
    folder.mkdir(parents=True, exist_ok=False)
    result = comparisons()
    result["releases"] = {}
    for name, cfg in release_cases():
        row = execute(cfg, folder / name)
        result["releases"][name] = row
        print(name, row["pole"]["growth_per_s"], row["max_shed_error_m2_s"], flush=True)
    save_json(folder / "vortex.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study(args.out)


if __name__ == "__main__":
    main()
