"""Redraw three published figures from the archived data, without a solver run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.figures import response_chart, style, verification
from tools.traces import load_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("docs"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads((args.archive / "results" / "verification.json").read_text())
    gust, moving = load_trace(args.archive, "rec-rad-gust-wake-32")
    _, fixed = load_trace(args.archive, "rec-rad-rigid-gust-wake-32")
    mount, springs = load_trace(args.archive, "rec-rad-spring-9-24")
    style()
    args.out.mkdir(parents=True, exist_ok=False)
    verification(data["comparisons"], args.out / "verification.png")
    response_chart(gust["case"], gust["lattice_dt_s"], moving, fixed, args.out / "gust.png")
    response_chart(mount["case"], mount["lattice_dt_s"], springs, None, args.out / "springs.png")


if __name__ == "__main__":
    main()
