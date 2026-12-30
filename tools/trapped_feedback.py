"""Compare identical physical cuts with unassigned spaces empty and air-filled."""

from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

from terra.cavity import _operators
from terra.output import save_json, sha256
from terra.trapped import fill_case
from tools.enclosed_study import compare
from tools.pocket_study import inspect
from tools.repair_feedback import changes, metrics, read, trace


def prefix(full, pilot, case, engine):
    """Check the updated engine on exactly the initial steps of each flow."""
    sample = read(pilot, "case")
    state = read(pilot, "status")
    n = sample["steps"]
    if (
        state["status"] != "complete"
        or state["samples"] != n
        or not 1 <= n <= case["steps"]
        or sample != dict(case, steps=n, snapshots=sample["snapshots"])
    ):
        raise ValueError("mismatched prefix pilot")
    if read(pilot, "metadata") != engine:
        raise ValueError("pilot fluid, geometry or software differs from the common build")
    with (full / "history.csv").open("rb") as f:
        rows = list(islice(f, n + 1))
    if len(rows) != n + 1 or b"".join(rows) != (pilot / "history.csv").read_bytes():
        raise ValueError("full run does not reproduce the common-build pilot history")
    return dict(
        steps=n,
        history_sha256=sha256(pilot / "history.csv"),
        case_sha256=sha256(pilot / "case.json"),
        metadata_sha256=sha256(pilot / "metadata.json"),
    )


def modes(points, cells, speed):
    """Rigid-wall modes on the same reference FE grid, excluding uniform pressure."""
    m, k, _, _ = _operators(points, cells)
    w2 = eigvalsh(k.toarray(), m.toarray())
    if abs(w2[0]) > 1e-8 * w2[1] or w2[1] <= 0:
        raise ValueError("expected just one uniform pressure mode in a chamber")
    return speed * np.sqrt(w2[1:]) / (2 * np.pi)


def chamber(folder, name, h, meta, pocket, item):
    """Check the actual selection, fluid mass, pressure shape and time resolution."""
    info = meta["pockets"][name]
    n = len(pocket["cell_ids"])
    mass = info["volume_m3"] * pocket["rho_kg_m3"]
    if (
        info["elements"] != n
        or info["cell_ids"] != pocket["cell_ids"]
        or info["fluid_mass_kg"] != mass
        or info["volume_m3"] != item["volume_m3"]
        or info["sound_m_s"] != pocket["sound_m_s"]
        or info["initial_Pa"] != pocket.get("initial_Pa", 0)
    ):
        raise ValueError("invalid chamber material, volume or topology")
    dt = meta["lattice_dt_s"]
    with np.load(folder / f"pocket-{name}.npz", allow_pickle=False) as a:
        p, points, cells = a["pressure_Pa"], a["points"], a["cells"]
        frequencies = modes(points, cells, info["sound_m_s"])
        mean = h[name + "_mean_Pa"][a["step"] - 1]
        if p.shape != (len(mean), info["nodes"]) or len(cells) != n:
            raise ValueError("invalid trapped air snapshot")
        nonuniform = abs(p - mean[:, None]).max()
        velocity = np.linalg.norm(a["velocity_m_s"], axis=2).max()
    return dict(
        elements=n,
        nodes=info["nodes"],
        mass_kg=mass,
        peak_saved_speed_m_s=velocity,
        max_saved_deviation_from_mean_Pa=nonuniform,
        first_rigid_Hz=frequencies[0],
        highest_rigid_Hz=frequencies[-1],
        modes_above_nyquist=int(np.sum(frequencies > 0.5 / dt)),
        first_mode_samples_per_period=1 / (dt * frequencies[0]),
        **item,
    )


def analyze(dry, filled, design, dry_pilot, filled_pilot):
    case = read(dry, "case")
    gas = fill_case(case, design)
    if read(filled, "case") != gas:
        raise ValueError("expected the same design and operating point with ambient air")
    base, extra = read(dry, "metadata"), read(filled, "metadata")
    # Older runs may be dry. Require byte-identical dry pilot histories from
    # the very build used for the enclosed-air simulation. Preserve both hashes.
    # The older dry archive predates explicit tags on endpoint loads and
    # accepted-step work. Only these additive labels may be absent. The
    # unchanged history is checked against a new dry-prefix run below.
    labels = dict(
        load_timing="mixed",
        force_basis="end equilibrium",
        increment_force_basis="work over accepted step",
    )
    if any(extra.get(k) != v or base.get(k, v) != v for k, v in labels.items()):
        raise ValueError("unexpected load timing or archived force basis")
    bridge = dict(base, source_sha256=extra["source_sha256"], **labels)
    names = {p["name"]: p for p in gas["pockets"][len(case["pockets"]) :]}
    if (
        dict(bridge, pockets=extra["pockets"]) != extra
        or {k: v for k, v in extra["pockets"].items() if k not in names} != base["pockets"]
        or set(names) != set(extra["pockets"]) - set(base["pockets"])
        or any(p.get("time_scheme") != "impulse" for p in base["pockets"].values())
        or set(base["pockets"]) != {"front", "aft"}
    ):
        raise ValueError("the same two viscous chambers and original specimen are required")
    pilots = dict(
        dry=prefix(dry, dry_pilot, case, bridge),
        filled=prefix(filled, filled_pilot, gas, extra),
    )
    rows, records, plots = {}, {}, {}
    for name, folder, cfg in [("dry", dry, case), ("filled", filled, gas)]:
        result, h, _, _ = inspect(folder, cfg, design)
        if not all(result["chambers"][k]["impulse_reconstructed"] for k in base["pockets"]):
            raise ValueError("could not reconstruct the two viscous impulses")
        result.update(metrics(h, result["peak"], tuple(result["chambers"])))
        result["folder"] = folder.name
        result["summary_sha256"] = sha256(folder / "summary.json")
        result["metadata_sha256"] = sha256(folder / "metadata.json")
        result["envelope_sha256"] = sha256(folder / "envelope.npz")
        rows[name] = result
        plots[name] = trace(h)
        records[name] = h
    full = records["filled"]
    volumes = {
        k: chamber(filled, k, full, extra, spec, rows["filled"]["chambers"][k])
        for k, spec in names.items()
    }
    for k in names:
        plots["filled"][k + "_mean_Pa"] = full[k + "_mean_Pa"][
            plots["filled"]["step"].astype(int) - 1
        ]
    groups = {k: extra[k] for k in ("astra_sha256", "design_sha256", "lattice_dt_s")}
    return dict(
        settings=gas,
        pilots=pilots,
        common=groups,
        trapped=volumes,
        dry_source_sha256=base["source_sha256"],
        filled_source_sha256=extra["source_sha256"],
        runs=rows,
        traces=plots,
        changes=changes(rows["filled"], rows["dry"]),
        differences=compare(full, records["dry"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dry", "filled", "design", "dry_pilot", "filled_pilot"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    if out.exists():
        parser.error("choose an unused output path")
    save_json(out, analyze(**args))


if __name__ == "__main__":
    main()
