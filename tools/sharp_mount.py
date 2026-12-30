"""Check matched sharp-wall releases on original and rebuilt spring specimens.

Each group has exactly one mesh, resolution, support, fluid binary and
structural source. If a complete run needs a bounded retry, replay_events
must account for the strict history and rejected trials before it enters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.sweep import _signature, sample
from tools import cut_flight
from tools.free_wing import AFTER, load_columns, mechanics, valid_intervals
from tools.replay_events import audit, eligible, read
from tools.wing_matrix import matrix


def inputs(specimen, level, speed, threads=1):
    if specimen == "original":
        tag = f"sharp-rec-rad-spring-{speed:g}-{level}"
        cfg = matrix(
            [level], [speed], threads, boundary="radiation", collision="recursive", wall="sharp"
        )[tag]
        return tag, cfg
    return cut_flight.run_name(specimen, level, speed), cut_flight.case(level, speed, threads)


def resolve(root, name, cfg):
    """Resolve only explicit strict or verified recovery paths."""
    initial = root / name
    if not initial.exists() and name.startswith("sharp-"):
        initial = root / (name + "-one")
    if read(initial, "case") != cfg:
        raise ValueError(f"expected the generated strict input for {name}")
    state = read(initial, "status")
    if state["status"] == "complete":
        return initial, None, None
    if state["status"] != "failed":
        raise ValueError(f"unfinished run {initial}")
    failure = dict(
        strict=initial.name,
        reason=state.get("error", state.get("exception", "failed")),
        samples=state["samples"],
        status_sha256=sha256(initial / "status.json"),
    )
    replay = root / (
        initial.name.replace("replay-", "recovered-", 1)
        if name.startswith("replay-")
        else "recovered-" + initial.name
    )
    if not replay.exists():
        return None, None, failure
    eligible(initial, cfg)
    retry = read(replay, "status")
    if read(replay, "case") != dict(cfg, link_retry=True):
        raise ValueError("wrong bounded replay configuration")
    if retry["status"] == "failed":
        failure.update(
            replay=replay.name,
            replay_reason=retry.get("error", retry.get("exception", "failed")),
            replay_samples=retry["samples"],
            replay_status_sha256=sha256(replay / "status.json"),
        )
        return None, None, failure
    return replay, audit(initial, replay, cfg), failure


def record(folder, specimen, designs, event, previous=None):
    cfg, key = _signature(folder)
    state = read(folder, "status")
    meta = read(folder, "metadata")
    summary = read(folder, "summary")
    if state["status"] != "complete" or state["samples"] != cfg.steps or meta["restart_step"]:
        raise ValueError("require a complete trajectory from rest")
    expected = (
        None if specimen in ("original", "full") else sha256(designs / specimen / "binary.npz")
    )
    if (
        cfg.wall != "sharp"
        or cfg.displaced_mass
        or meta.get("design_sha256") != expected
        or bool(event) != cfg.link_retry
        or (not event and summary.get("retried_steps", 0))
        or not np.isclose(
            meta["structural_mass_kg"], meta["effective_mass_kg"], rtol=1e-10, atol=1e-16
        )
    ):
        raise ValueError("inconsistent wall, specimen, physical mass or retry")
    # Group with the strict problem only after exact accounting of the retry.
    key.update(link_retry=False, source_sha256=meta["source_sha256"])
    hashes = {
        k: sha256(folder / k)
        for k in ["case.json", "history.csv", "metadata.json", "status.json", "summary.json"]
    }
    if previous is not None and previous["hashes"] == hashes and previous["event"] == event:
        return key, previous
    fit = sample(folder, cfg, AFTER)
    out = mechanics(load_columns(folder / "history.csv"), cfg, AFTER)
    if fit["peak_coupling_ratio"] > 1 or summary["max_ratio"] > 1:
        raise ValueError("unconverged coupling")
    return key, dict(
        run=folder.name,
        speed_m_s=cfg.speed_m_s,
        level=cfg.cells_per_chord,
        specimen=specimen,
        steps=cfg.steps,
        hashes=hashes,
        event=event,
        rig=meta.get("rig"),
        dry_mass_kg=meta["total_dry_mass_kg"],
        solid_mass_kg=meta["structural_mass_kg"],
        frequencies_Hz=meta["mounted_frequencies_Hz"],
        peak_lattice_mach=summary["max_lattice_mach"],
        peak_density_departure=summary["peak_density_departure"],
        peak_saved_stress_Pa=summary.get("snapshot_peak_stress_Pa", summary["peak_stress_Pa"]),
        fit=fit,
        **out,
    )


def schedule(levels, speeds, also=()):
    """Keep complete refinement levels separate from individual fine-grid controls."""
    plan = {}
    for n, u in [*((n, u) for n in levels for u in speeds), *also]:
        level, speed = int(n), float(u)
        if level <= 0 or not 0 < speed < np.inf:
            raise ValueError("positive resolution and finite positive speed required")
        group = plan.setdefault(level, [])
        if speed in group:
            raise ValueError("duplicate comparison")
        group.append(speed)
    return plan


def collect(root, designs, specimens, levels, speeds, threads=1, previous=None, also=()):
    root = Path(root)
    archive = {}
    modules = [
        Path(__file__),
        Path(__file__).with_name("free_wing.py"),
        Path(__file__).with_name("cut_flight.py"),
        Path(__file__).with_name("replay_events.py"),
    ] + [Path(__file__).parents[1] / "terra" / n for n in ("response.py", "sweep.py", "wing.py")]
    version = {p.name: sha256(p) for p in modules}
    if previous is not None and previous["analysis_sha256"] == version:
        archive = previous["runs"]
    results = {}
    failures = {}
    groups = {}
    pairs = {}
    for n, values in schedule(levels, speeds, also).items():
        for specimen in specimens:
            group = dict(rows=[], unavailable=[])
            for u in sorted(values):
                name, cfg = inputs(specimen, n, u, threads)
                if name in results or name in failures:
                    raise ValueError("duplicate comparison")
                folder, event, failure = resolve(root, name, cfg)
                if failure:
                    failures[name] = failure
                if folder is None:
                    group["unavailable"].append(u)
                    continue
                key, row = record(folder, specimen, Path(designs), event, archive.get(name))
                if key != group.setdefault("inputs", key):
                    raise ValueError("cannot pool unlike models or builds")
                results[name] = row
                group["rows"].append(name)
                if specimen != "original":
                    # Link only equal grids, software, flow and fixture properties.
                    if not row["rig"] or row["rig"]["mass_reference"] != "uncut":
                        raise ValueError("expected the same uncut assembly calibration")
                    fixed = {
                        k: v for k, v in row["rig"].items() if "stiffness" in k or "damping_N" in k
                    }
                    key = {k: v for k, v in key.items() if k != "design_sha256"}
                    signature = dict(common=key, fixture=fixed)
                    if signature != pairs.setdefault(n, signature):
                        raise ValueError("cannot compare unrelated specimen releases")
            group["brackets"] = valid_intervals(
                [results[r]["fit"] for r in group["rows"]], group["unavailable"]
            )
            groups[f"{specimen}-{n}"] = group
    return dict(
        analysis_sha256=version, after_s=AFTER, runs=results, failures=failures, groups=groups
    )


def table(data):
    rows = [
        "| Specimen | Sites/c | U (m/s) | Hz | Pitch rate (1/s) | Energy rate (1/s) | Peak pitch (°) | Direction | Retries |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for item in data["runs"].values():
        fit = item["fit"]
        best = fit["windows"]["full"]["pitch"]
        event = item["event"]
        value = item["budget"]["energy_rate_per_s"]
        pitch = f"{best['frequency_Hz']:.4f} | {best['growth_per_s']:+.4f}" if best else "— | —"
        energy = f"{value:+.4f}" if value is not None else "—"
        rows.append(
            f"| {item['specimen']} | {item['level']} | {item['speed_m_s']:g} | {pitch} | {energy} | {fit['peak_abs_pitch_deg']:.5g} | {fit['direction']} | {event['retries'] if event else 0} |"
        )
    for name, failure in data["failures"].items():
        if name not in data["runs"]:
            rows.append(
                f"| {name} | — | — | — | — | — | — | failed after {failure['samples']} | — |"
            )
    return "\n".join(rows) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--designs", type=Path, default=Path("runs/recovered-geometry"))
    p.add_argument(
        "--specimens", choices=("original", *cut_flight.NAMES), nargs="+", default=["original"]
    )
    p.add_argument("--levels", type=int, nargs="+", default=[16, 24])
    p.add_argument("--speeds", type=float, nargs="+", default=[4, 5, 6, 7, 9])
    p.add_argument(
        "--also",
        action="append",
        nargs=2,
        metavar=("LEVEL", "SPEED"),
        default=[],
        help="add one resolution and speed to the matrix, repeat for additional points",
    )
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cache", type=Path)
    p.add_argument("--study", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.study:
        result = json.loads(a.study.read_text())
    else:
        result = collect(
            a.runs,
            a.designs,
            a.specimens,
            a.levels,
            a.speeds,
            a.threads,
            None if not a.cache else json.loads(a.cache.read_text()),
            also=a.also,
        )
    a.out.mkdir(parents=True, exist_ok=False)
    save_json(a.out / "mounted.json", result)
    (a.out / "table.md").write_text(table(result))


if __name__ == "__main__":
    main()
