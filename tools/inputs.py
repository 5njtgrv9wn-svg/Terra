"""Recover JSON cases from Terra's archived comparisons. No solver is run.

    python tools/inputs.py --out runs/study-cases docs/results/*.json

Use terra run on a recovered case. A design, restart or external source
that depends on a second run still needs its matching command-line option.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def extract(folder, records):
    names = set()
    pending = {}
    for p in records:
        record = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "sources.json" and "case" not in record:
            continue
        c = record["case"]
        if p.name in names:
            raise ValueError(f"duplicate name {p.name}")
        names.add(p.name)
        if c["kind"] == "validation":
            print(
                p.stem,
                "uses terra validate",
                "--agard" if c.get("agard") else "",
                "--astra" if c.get("astra") else "",
            )
            continue
        if c["kind"] == "wing-evolution":
            wing_name, design_name = p.stem + "-wing.json", p.stem + "-design.json"
            if wing_name in names or design_name in names:
                raise ValueError(f"duplicate evolution input {p.name}")
            names.update((wing_name, design_name))
            pending[wing_name], pending[design_name] = c["wing"], c["design"]
            print(
                p.stem,
                "uses terra evolve",
                folder / wing_name,
                folder / design_name,
                "--cycles",
                c["cycles"],
            )
            continue
        pending[p.name] = c
        for key, option in (
            ("design_sha256", "--design"),
            ("seed_sha256", "--seed"),
            ("load_sha256", "--source"),
            ("input_sha256", "--source"),
            ("restart_step", "--restart"),
        ):
            if record.get(key):
                print(p.stem, "requires", option, record[key])
    folder.mkdir(parents=True, exist_ok=False)
    for name, c in pending.items():
        (folder / name).write_text(
            json.dumps(c, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return len(pending)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("records", type=Path, nargs="+")
    args = p.parse_args()
    n = extract(args.out, args.records)
    print(f"Recovered {n} cases in {args.out}")


if __name__ == "__main__":
    main()
