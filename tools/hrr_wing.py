"""Compare an optional local stress blend with unmodified WALE on one moving wing."""

from __future__ import annotations

import argparse
from pathlib import Path

from terra.output import save_json, sha256
from tools.exterior_study import WALLS, generate, matrix, report
from tools.grid_phase import read_json


def comparisons(levels, walls):
    """Vary one collision choice within each grid and wall pair."""
    for key, cfg, _ in matrix(levels, [6], [wall + "-wale" for wall in walls]):
        cfg = dict(cfg, checkpoint_every=0)
        name = key.replace("wallmix-", "stressblend-")
        yield name, cfg, 0
        yield name + "-hrr", dict(cfg, hrr="defect"), 0


def summarize(data, root):
    """Keep guarded prefixes and compare rates only for two complete histories."""
    pairs = {}
    rows = data["runs"]
    for name, control in rows.items():
        if name.endswith("-hrr"):
            continue
        if name + "-hrr" not in rows or "hrr" in control["settings"]:
            raise ValueError("unmatched wing pair")
        variant = rows[name + "-hrr"]
        if variant["settings"] != dict(control["settings"], hrr="defect"):
            raise ValueError("unmatched wing pair")
        complete = control["status"] == variant["status"] == "complete"
        row = {"both_complete": complete}
        if variant["status"] == "complete":
            file = root / (name + "-hrr") / "summary.json"
            if sha256(file) != variant["summary_sha256"]:
                raise ValueError("stress blend summary changed after audit")
            summary = read_json(file)
            a, b = summary["peak_mean_hrr_weight"], summary["max_hrr_weight"]
            if not 0 < a <= b <= 1:
                raise ValueError("invalid sampled stress blend")
            row.update(peak_mean_hrr_weight=a, max_hrr_weight=b)
        if complete:
            row["change_mean_CD"] = variant["mean_CD"] - control["mean_CD"]
            row["change_rms_CL"] = variant["rms_CL"] - control["rms_CL"]
            for key in ("CD", "CL", "CM"):
                metric = "rms_above_80pct_Nyquist"
                x = control["spectra"][key][metric]
                y = variant["spectra"][key][metric]
                row[key + "_high_rms_ratio"] = y / x if x else None
        pairs[name] = row
    if not pairs or len(pairs) * 2 != len(rows):
        raise ValueError("incomplete set of pairs")
    return dict(data, pairs=pairs, analysis_sha256=sha256(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--generate", type=Path)
    where.add_argument("--runs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--levels", type=int, nargs="+", default=[16])
    parser.add_argument("--walls", choices=WALLS, nargs="+", default=["roma", "bao5"])
    args = parser.parse_args()
    configs = comparisons(args.levels, args.walls)
    if args.generate:
        if args.out:
            parser.error("use --generate alone")
        generate(args.generate, configs)
        return
    if args.out is None or args.out.exists():
        parser.error("choose a new output file")
    data = report(args.runs, configs)
    save_json(args.out, summarize(data, args.runs))


if __name__ == "__main__":
    main()
