"""Exact-input WALE stress-blend comparison on ASTRA a031e24 only.

Use the nominal 40/c mirrored AGREE trajectory for both cases. Pilots use
the baseline short startup and are excluded from all work comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from terra.output import sha256
from terra.wing import _astra_sources
from tools import agree_analysis as report
from tools import agree_data as ag
from tools import agree_orbit as driver
from tools import agree_prefix as prefix

SOURCE_TREE = "9c436cb52542a8e32946ec26dff5c71eed862836d967d2e87979105277bf02af"


def require_build(astra, source):
    tree = _astra_sources(astra)
    tree.pop("build/libastra_les.so")
    header = "../solver/physics/types.h"
    tree[header] = sha256(Path(astra.__file__).parent / header)
    blob = json.dumps(tree, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(blob).hexdigest() != SOURCE_TREE:
        raise ValueError("use the ASTRA a031e24 build for both WALE controls")
    if source["driver_sha256"] != {
        p.name: sha256(p) for p in (Path(ag.__file__), Path(driver.__file__))
    }:
        raise ValueError("motion driver differs from baseline")


def main():
    import astra_les as astra

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--data", type=Path, default=ag.DATA)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--model", choices=("wale", "defect"), required=True)
    args = p.parse_args()
    ref = ag.reference(args.data)
    c, base = report.checked(args.baseline, ref)[:2]
    require_build(astra, base)
    prefix.trace(
        astra,
        replace(c, pilot=args.pilot),
        ref,
        base,
        args.destination,
        hybrid=args.model == "defect",
    )


if __name__ == "__main__":
    main()
