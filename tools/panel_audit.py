"""Run the clamped wing clearance screen without an ASTRA installation."""

import argparse
import json
from pathlib import Path

from terra.panel_audit import audit


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="completed wing run")
    p.add_argument("--design", type=Path, help="completed wing-design run to test")
    p.add_argument("--pressure-pa", type=float, help="uniform inward pressure in Pa (default ½ρU²)")
    p.add_argument("--out", type=Path, help="new JSON report file (default stdout)")
    args = p.parse_args(argv)
    try:
        result = audit(args.source, args.design, pressure_Pa=args.pressure_pa)
        encoded = json.dumps(result, indent=2, allow_nan=False)
        if args.out is None:
            print(encoded)
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as stream:
                print(encoded, file=stream)
            print(f"positive_clearance={result['positive_clearance']}  {args.out}")
    except (OSError, TypeError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
