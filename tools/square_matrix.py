"""Reproducible square flag controls and short timing cases, with no solver launch."""

from __future__ import annotations

import argparse
from pathlib import Path

from terra.output import save_json
from terra.square_flag import SquareFlag


def configurations(n, threads):
    base = 20 if n == 16 else n + (n // 4 // 2) * 2

    def build(*, seconds=40, half=False, fine=False, box=(2, 7, 8, 4), seed=0.001, **params):
        speed = 0.016 if half else 0.032
        steps = round(seconds * n / speed)
        cfg = dict(
            kind="square-flag",
            cells_per_length=n,
            plate_cells=2 * base if fine else base,
            lattice_speed=speed,
            steps=steps,
            ramp_steps=round(2 * n / speed),
            seed_m_s=seed,
            threads=threads,
            box=list(box),
            snapshots=81,
            **params,
        )
        SquareFlag(**{k: v for k, v in cfg.items() if k != "kind"})
        return cfg

    for label, kw in [
        ("", {}),
        ("negative", dict(seed=-0.001)),
        ("double", dict(seed=0.002)),
        ("fine", dict(fine=True)),
        ("markers", dict(marker_subdivision=2)),
        ("linear", dict(marker_kernel="linear")),
        ("on-plane", dict(offset_dx=0.5)),
        ("linear-plane", dict(marker_kernel="linear", offset_dx=0.5)),
        ("compact", dict(box=(1.75, 4.25, 2, 4))),
        ("compact-linear", dict(box=(1.75, 4.25, 2, 4), marker_kernel="linear")),
        ("compact-perturbed", dict(box=(1.75, 4.25, 2, 4), seed=0.05)),
        ("perturbed", dict(seed=0.05)),
        *(
            [
                (label, dict(fine_box=box, **kwargs))
                for label, kwargs in [
                    ("local", {}),
                    ("local-long", dict(seconds=80)),
                    ("local-long-linear", dict(seconds=80, marker_kernel="linear")),
                    ("local-long-perturbed", dict(seconds=80, seed=0.05)),
                    ("local-long-mirrored", dict(seconds=80, seed=-0.001)),
                    ("local-long-fine", dict(seconds=80, fine=True)),
                    ("local-linear", dict(marker_kernel="linear")),
                    ("local-perturbed", dict(seed=0.05)),
                ]
                for box in [((n, 5 * n // 2, n // 2), (5 * n, 11 * n // 2, 7 * n // 2))]
            ]
            if n >= 16 and n % 4 == 0
            else []
        ),
        ("half", dict(half=True)),
        ("offset", dict(offset_dx=0.25)),
        ("tall", dict(box=(2, 7, 4, 8))),
        ("narrow", dict(box=(2, 7, 2, 8))),
        ("small", dict(box=(1.75, 4.25, 3, 3))),
        ("sweeps", dict(ib_iterations=12)),
        ("long", dict(seconds=80)),
    ]:
        cfg = build(**kw)
        name = "-".join(k for k in ["square", label, str(n)] if k)
        yield name, cfg
        yield "pilot-" + name, dict(cfg, steps=800 if n == 8 else 120, snapshots=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=[8, 12, 16, 24, 32])
    parser.add_argument("--threads", type=int, default=5)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=False)
    for n in opts.levels:
        for name, cfg in configurations(n, opts.threads):
            save_json(opts.out / (name + ".json"), cfg)


if __name__ == "__main__":
    main()
