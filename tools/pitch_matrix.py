"""Reproduce a finite-wing pitch study and matching short timing inputs.

python tools/pitch_matrix.py --out runs/pitch-inputs --levels 16 24 --speeds 2 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.pitch import pitch_case


def case(
    mode="forced",
    speed=6,
    *,
    n=16,
    wall="sharp",
    lattice=0.06,
    cycles=None,
    threads=5,
    offset=0.0,
    box=(1.5, 3.5, 1.0, 1.5),
    kernel="roma",
    alpha=15.0,
    re=1000.0,
    cs=0.0,
    hold=12.0,
    shape=(32, 16, 2),
):
    # Only dimensionless coefficients are compared. Choose the same physical
    # chord and velocity as the other Terra wing studies for convenience.
    chord = 0.08
    u = 7.5
    if cycles is None:
        cycles = 30 if mode == "free" else max(8, int(np.ceil(40 / speed)))
    if cycles <= 0 or speed <= 0 or re <= 0:
        raise ValueError("use positive duration, reduced speed and Reynolds number")
    dtau = lattice / n
    duration = round(hold / dtau) + int(np.ceil(cycles * speed / dtau - 1e-10))
    motion = dict(mode=mode, axis_fraction=0.5, hold_chords=hold)
    if mode == "forced":
        motion.update(amplitude_deg=5.0, reduced_speed=speed, rise_cycles=1.0)
    if mode == "free":
        motion.update(inertia=1.55, stiffness=1.686, damping=0.0)
    cfg = dict(
        kind="pitch",
        pitch=motion,
        chord_m=chord,
        span_m=2 * chord,
        alpha_deg=alpha,
        shape=list(shape),
        thickness_ratio=0.15,
        rho_kg_m3=1.2,
        nu_m2_s=u * chord / re,
        speed_m_s=u,
        cells_per_chord=n,
        lattice_speed=lattice,
        clearance=list(box),
        cs=cs,
        boundary="radiation",
        collision="recursive",
        wall=wall,
        displaced_mass=wall == "diffuse",
        ib_iterations=6,
        steps=duration,
        ramp_steps=round(3 / dtau),
        threads=threads,
        snapshots=81,
        controls=dict(rtol=1e-5, omega=0.9, velocity_atol=1e-9, force_atol=1e-10),
    )
    if kernel != "roma":
        cfg["marker_kernel"] = kernel
    if offset:
        cfg["offset_dx"] = offset
    pitch_case({k: v for k, v in cfg.items() if k != "kind"})
    return cfg


def pilot(cfg):
    # Shorten the hold to include a moving wall in the cost measurement.
    out = dict(cfg, snapshots=2, ramp_steps=20, steps=120)
    out["pitch"] = dict(
        cfg["pitch"], hold_chords=30 * cfg["lattice_speed"] / cfg["cells_per_chord"]
    )
    return out


def matrix(levels, speeds, walls, threads):
    for n in levels:
        for scheme in walls:
            wall = "sharp" if scheme == "sharp" else "diffuse"
            opts = dict(
                n=n, wall=wall, threads=threads, kernel=scheme if scheme == "linear" else "roma"
            )
            variants = [(f"u{u:g}", dict(speed=u)) for u in speeds]
            variants += [
                ("free", dict(mode="free")),
                ("free-short", dict(mode="free", cycles=8)),
                ("stationary", dict(mode="fixed")),
                ("re400", dict(mode="fixed", alpha=22.0, re=400.0)),
                ("half-dt", dict(lattice=0.03)),
                ("offset", dict(offset=0.5)),
                ("large", dict(box=(2.5, 5.5, 1.75, 2.5))),
                ("wide", dict(box=(1.5, 3.5, 1.75, 2.5))),
                ("long", dict(cycles=16)),
                ("panels", dict(shape=(64, 24, 4))),
            ]
            if wall == "sharp":
                variants += [
                    ("skin", {}),
                    ("u2-skin", dict(speed=2)),
                    ("free-skin", dict(mode="free")),
                ]
            for name, params in variants:
                stem = f"pitch-{scheme}-{name}-{n}"
                cfg = case(**opts, **params)
                if name.endswith("skin"):
                    cfg["skin_panels"] = 96
                yield stem, cfg
                yield "pilot-" + stem, pilot(cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--levels", type=int, nargs="+", default=[16, 24, 32])
    p.add_argument("--speeds", type=float, nargs="+", default=[2, 4, 4.25, 4.5, 6, 10])
    p.add_argument(
        "--walls", choices=["sharp", "roma", "linear"], nargs="+", default=["sharp", "roma"]
    )
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    for name, cfg in matrix(args.levels, args.speeds, args.walls, args.threads):
        (args.out / (name + ".json")).write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
