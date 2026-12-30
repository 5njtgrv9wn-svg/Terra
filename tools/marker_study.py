"""Check phase sensitivity and steady drag at a fixed physical position."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.grid_phase import case, fixed_record, pair

POSITIONS = (5, 15, 30, 125, 250, 375, 500)
KERNELS = ("roma", "bao5")
LEVELS = (16, 24, 32)
SPEEDS = (6, 9)


def label(n, speed, rule, height):
    phase = ("up" if height >= 0 else "down") + f"{abs(height):03d}"
    return f"{rule}-{n}-{speed}-{phase}"


def variants():
    for n in LEVELS:
        for speed in SPEEDS:
            for distance in (0, *POSITIONS):
                for z in [distance, -distance] if distance else [0]:
                    for rule in KERNELS:
                        config = case(n, speed, "diffuse", z / 1000)
                        if rule != "roma":
                            config["marker_kernel"] = rule
                        yield label(n, speed, rule, z), config


def generate(path):
    path.mkdir(parents=True, exist_ok=False)
    for name, config in variants():
        save_json(path / (name + ".json"), config)


def summarize(records):
    """Give every eighth of a lattice cell equal weight in the phase RMS."""
    if set(records) != {0, *POSITIONS, *(-z for z in POSITIONS)}:
        raise ValueError("need paired offsets covering one full cell")
    pairs = [pair(d / 1000.0, records[d], records[-d]) for d in POSITIONS]
    means = np.asarray([records[i]["mean"] for i in range(-500, 500, 125)])
    if means.shape != (8, 3) or not np.isfinite(means).all():
        raise ValueError("invalid periodic phase measurements")
    # -1/2 and +1/2 differ only by a shift of one complete lattice node.
    mismatch = float(np.max(abs(records[500]["mean"] - records[-500]["mean"])))
    if not np.isfinite(mismatch) or mismatch > 1.0e-6:
        raise ValueError("integer shift did not reproduce loads")
    near = pairs[0]
    drift = {k: near["drift_" + k] / near["d"] for k in ("CL", "CM_ea")}
    return dict(
        phases=records,
        paired=pairs,
        integer_shift_defect=mismatch,
        max_reflection_defect=max(r["mirror_defect"] for r in pairs),
        center_mean=records[0]["mean"],
        lift_slope_per_cell=near["CL"] / near["d"],
        moment_slope_per_cell=near["CM_ea"] / near["d"],
        secant_drift_per_cell=drift,
        rms_CL=np.sqrt(np.mean(means[:, 0] ** 2)),
        rms_CM_ea=np.sqrt(np.mean(means[:, 1] ** 2)),
        mean_CD=np.mean(means[:, 2]),
        range_CD=np.ptp(means[:, 2]),
        mean_slip_m_s=np.mean([records[i]["mean_slip_m_s"] for i in range(-500, 500, 125)]),
    )


def report(root, *, reference=None, levels=LEVELS, speeds=SPEEDS):
    sources, groups, matched = {}, {}, 0
    for n in levels:
        for speed in speeds:
            by_kernel = {}
            for kernel in KERNELS:
                records = {}
                for z in (0, *POSITIONS, *(-i for i in POSITIONS)):
                    name = label(n, speed, kernel, z)
                    p = root / name
                    cfg = case(n, speed, "diffuse", z / 1000)
                    if kernel != "roma":
                        cfg["marker_kernel"] = kernel
                    r = fixed_record(p, cfg, sources)
                    if kernel == "roma" and reference and abs(z) <= 30:
                        offset = ("up" if z > 0 else "down") + f"{abs(z):03d}" if z else "zero"
                        original = reference / f"phase-{n}-{speed}-diffuse-{offset}"
                        if sha256(original / "history.csv") != sha256(p / "history.csv"):
                            raise ValueError(f"original Roma history changed in {name}")
                        matched += 1
                    with (p / "history.csv").open() as stream:
                        keys = stream.readline().strip().split(",")
                        slip = np.loadtxt(stream, delimiter=",", usecols=keys.index("slip_rms_m_s"))
                    if not np.isfinite(slip).all() or len(slip) != cfg["steps"] or slip.min() < 0:
                        raise ValueError(f"invalid slip history in {name}")
                    r["mean_slip_m_s"] = float(np.mean(slip[-(len(slip) // 4) :]))
                    records[z] = r
                by_kernel[kernel] = summarize(records)
            groups[f"{n}-{speed}"] = dict(n=n, speed_m_s=speed, kernels=by_kernel)
    return dict(
        source=sources,
        matched_histories=matched,
        groups=groups,
        labels=["CL", "CM_ea", "CD"],
        sample_window_chords=[18, 24],
        rms_phases_dx=np.arange(-4, 4) / 8,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate", type=Path)
    group.add_argument("--runs", type=Path)
    parser.add_argument("--reference", type=Path, help="optional original Roma flow histories")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.generate:
        if a.out or a.reference:
            parser.error("--generate only writes the inputs")
        generate(a.generate)
    else:
        if not a.out:
            parser.error("--runs requires --out")
        if a.out.exists():
            raise FileExistsError(a.out)
        save_json(a.out, report(a.runs, reference=a.reference))


if __name__ == "__main__":
    main()
