"""Compare aerodynamic work and reflection symmetry on vertically shifted lattices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.beam_orbit import SETTLE, setup
from tools.beam_orbit_audit import _history, report
from tools.beam_orbit_plot import KEYS, LABEL
from tools.beam_study import WALLS


def split_mismatch(delta):
    """Orthogonal RMS components of a cycle-by-phase difference field.

    Average over cycles at fixed phase before projecting the fundamental.
    This separates a repeating higher harmonic from variation between
    cycles, irrespective of the duration of the forcing period.
    """
    if delta.ndim != 2 or not delta.size or not np.isfinite(delta).all():
        raise ValueError("expected a finite period-by-phase array")
    phase = delta.mean(axis=0)
    mean = phase.mean()
    fluctuation = phase - mean
    n = len(phase)
    if n < 2:
        raise ValueError("a cycle needs two or more phases")
    spectrum = np.fft.rfft(fluctuation)
    fundamental = np.fft.irfft(np.where(np.arange(len(spectrum)) == 1, spectrum, 0), n)
    result = dict(
        mean=abs(mean),
        fundamental=np.sqrt(np.mean(fundamental**2)),
        higher=np.sqrt(np.mean((fluctuation - fundamental) ** 2)),
        variable=np.sqrt(np.mean((delta - phase) ** 2)),
    )
    if not np.isclose(
        np.linalg.norm(list(result.values())), np.sqrt(np.mean(delta**2)), rtol=1e-12, atol=1e-20
    ):
        raise ValueError("unclosed reflection RMS")
    return result


def reflection(a, b, n):
    """Compare each phase with the opposite phase *in the same cycle*.

    Lift and the generalized beam loads reverse under reflection in z.
    Drag and signed work do not. A departure can include startup drift
    and spontaneously asymmetric flow as well as numerical error.
    """
    if type(n) is not int or n <= 0 or n % 2:
        raise ValueError("reflection requires an even number of steps")
    rows = {}
    for field, sign in (("CL", -1), ("CD", 1), *((f"Q{i}_Nm", -1) for i in range(8))):
        x, y = a[field], b[field]
        if (
            x.ndim != 1
            or x.shape != y.shape
            or not x.size
            or len(x) % n
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("expected aligned complete reflected cycles")
        x = x.reshape(-1, n)
        y = sign * np.roll(y.reshape(-1, n), n // 2, axis=1)
        delta = x - y
        scale = np.sqrt((np.var(x) + np.var(y)) / 2)
        rms = np.sqrt(np.mean(delta**2))
        rows[field] = dict(
            mean_difference=delta.mean(),
            rms_difference=rms,
            rms_over_fluctuation=rms / scale if scale else None,
            by_period_rms=np.sqrt(np.mean(delta**2, axis=1)),
            rms_components=split_mismatch(delta),
        )
    return rows


def registration(settings, ref):
    cfg = settings["beam"]
    wall = "sharp" if cfg.get("wall") == "sharp" else cfg.get("marker_kernel", "roma")
    dz = cfg["offset_dx"]
    level = cfg["cells_per_chord"]
    if wall not in WALLS or settings != setup(ref, wall, level, 0.05, offset=dz):
        raise ValueError("only vertical registration and the wall representation may differ")
    return level, wall, dz


def collect(paths):
    """Audit all native loads before matching each grid to its centered control."""
    data = report(paths)
    entries = {}
    common = None
    fixtures = {}
    for path in paths:
        row = data["runs"][path.name]
        s = row["settings"]
        level, wall, dz = registration(s, data["reference"])
        n = s["steps_per_period"]
        if common is None:
            common = (level, n)
        if common != (level, n) or (wall, dz) in entries:
            raise ValueError("use one level and distinct registrations for each wall")
        with np.load(path / "motion.npz", allow_pickle=False) as f:
            for k in ("q", "v", "a", "K", "M", "points"):
                v = f[k]
                if not np.array_equal(fixtures.setdefault(k, v), v):
                    raise ValueError("path, dry operator or nominal geometry changed")
        h = _history(path, s["beam"]["steps"])
        if not np.array_equal(h["step"], np.arange(1, len(h["step"]) + 1)):
            raise ValueError("unmatched clocks")
        if sha256(path / "history.csv") != row["sha256"]["history"]:
            raise ValueError("history changed during comparison")
        # The last half of the stationary first cycle is beyond the inlet ramp.
        if s["beam"]["ramp_steps"] > n // 2:
            raise ValueError("stationary interval overlaps the ramp")
        fixed = slice(n // 2, n)
        samples = slice(n * SETTLE, None)
        work = np.array([[v["exterior"][k] for k in KEYS] for v in row["cycles"]])
        control = dict(
            wall=wall,
            offset_dx=dz,
            level=level,
            stationary_mean_CL=h["CL"][fixed].mean(),
            stationary_mean_CD=h["CD"][fixed].mean(),
            mean_CL=h["CL"][samples].mean(),
            std_CL=h["CL"][samples].std(),
            mean_CD=h["CD"][samples].mean(),
            mean_work_J=dict(zip(KEYS, work.mean(axis=0))),
            mean_nonharmonic=np.mean([v["exterior_nonharmonic_fraction"] for v in row["cycles"]]),
        )
        if wall == "sharp":
            control.update(
                changed_steps=int(
                    np.count_nonzero(h["covered_sites"][samples] + h["uncovered_sites"][samples])
                ),
                covered=int(h["covered_sites"][samples].sum()),
                uncovered=int(h["uncovered_sites"][samples].sum()),
                min_solid_sites=int(h["solid_sites"][samples].min()),
                max_solid_sites=int(h["solid_sites"][samples].max()),
            )
        entries[wall, dz] = (path.name, control, {k: v[samples] for k, v in h.items()})
    checks = {}
    mirrors = {}
    for (wall, dz), (name, row, h) in sorted(entries.items()):
        if (wall, 0) not in entries:
            raise ValueError("include the centered control for each wall")
        base = entries[wall, 0][1]
        row["change_from_center_J"] = {
            k: row["mean_work_J"][k] - base["mean_work_J"][k] for k in KEYS
        }
        checks[name] = row
        # The centered case supplies an internal half-period check. +/-0.5
        # differ at the far boundary. Only pair actual opposite placements.
        if dz >= 0 and (wall, -dz) in entries:
            inverse, _, other = entries[wall, -dz]
            mirrors[name] = dict(partner=inverse, signals=reflection(h, other, n))
    return dict(
        data, registrations=checks, reflection=mirrors, registration_sha256=sha256(Path(__file__))
    )


def table(data):
    lines = [
        "| Wall | Offset (cell) | Fixed mean lift coefficient | Bending (µJ) | Torsion (µJ) | Net (µJ) | Change (µJ) | Nonharmonic | Site-change steps |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["registrations"].values():
        x, y, z = (r["mean_work_J"][k] * 1e6 for k in KEYS)
        shift = r["change_from_center_J"]["total_J"] * 1e6
        lines.append(
            f"| {LABEL[r['wall']]} | {r['offset_dx']:+.2f} | {r['stationary_mean_CL']:+.5f} "
            f"| {x:+.3f} | {y:+.3f} | {z:+.3f} | {shift:+.3f} | {r['mean_nonharmonic']:.2%} "
            f"| {r.get('changed_steps', '—')} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--study", type=Path)
    a = p.parse_args()
    if a.study:
        if a.runs or a.out:
            p.error("use --study alone")
        data = json.loads(a.study.read_text())
    else:
        if not a.runs or not a.out or a.out.exists():
            p.error("provide input runs and a new result file")
        data = collect(a.runs)
        save_json(a.out, data)
    print(table(data))


if __name__ == "__main__":
    main()
