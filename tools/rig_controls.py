"""Matched section and finite-span tests at the tunnel speeds. SI units."""

from __future__ import annotations

import argparse
from pathlib import Path

from terra.output import save_json
from tools.sodja import ADJACENT, MEASURED, case


def controls(config, n, section=True):
    """Vary numerical parameters one at a time at the reported onset."""
    u = MEASURED[config]["speed_m_s"]
    start = f"link-sodja{config}-s" if section else f"link-wing{config}-s"

    def make(speed=u, **params):
        return case(config, speed=speed, cells=n, wall="sharp", section=section, **params)

    for v in sorted({*ADJACENT[config], u}):
        yield f"{start}{v:g}-{n}", make(v)
    half = make(lattice=0.03)
    # Preserve the actual coarse physical duration including lattice rounding.
    for field in ("steps", "ramp_steps", "checkpoint_every"):
        half[field] = make()[field] * 2
    for variant, cfg in [
        ("tiny", make(gust=0.003)),
        ("half-dt", half),
        ("shift", dict(make(), offset_dx=0.25)),
        ("large", dict(make(), clearance=[3.0, 7.0, 2.0, 3.0])),
        ("long", make(duration=3.6)),
        ("no-sgs", dict(make(), cs=0.0)),
        ("panels", dict(make(), shape=[128, 1 if section else 24, 2])),
    ]:
        yield f"{start}{u:g}-{variant}-{n}", cfg


def generate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    for config in MEASURED:
        for section in (True, False):
            for n in [16, 32, 64, 96, 128] if section else [16, 24, 32]:
                for name, cfg in controls(config, n, section):
                    test = dict(cfg, steps=1500 if section else 60, snapshots=3, checkpoint_every=0)
                    save_json(folder / f"{name}.json", cfg)
                    save_json(folder / f"pilot-{name}.json", test)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    generate(p.parse_args().out)
