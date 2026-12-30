"""Compare sharp-wall generalized loads under strictly proportional imposed orbits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools import orbit_sites
from tools.beam_orbit import SETTLE
from tools.beam_orbit_audit import _complex, _history, _norm, completed
from tools.beam_study import _close
from tools.neutral_mode import reference


def ratio(base, other):
    """The largest motion in the set defines the display scale."""
    a, b = base["angle_deg"], other["angle_deg"]
    if base["beam"]["wall"] != "sharp" or not (0 < b <= a) or dict(other, angle_deg=a) != base:
        raise ValueError("need proportional sharp-wall cases on one grid and clock")
    return a / b


def scaled_motion(base, test, factor):
    """Match every endpoint including startup, not just the periodic part."""
    with np.load(base, allow_pickle=False) as left, np.load(test, allow_pickle=False) as right:
        for k in ("step", "points", "K", "M", "M_displaced"):
            if not np.array_equal(left[k], right[k]):
                raise ValueError(f"changed structural array {k}")
        for k in ("q", "v", "a"):
            _close(left[k], factor * right[k], k, rtol=1e-11, atol=1e-14)
        return left["K"]


def increments(h, n, factor):
    """Separate a phase coincidence from persistence over the rest of the cycle."""
    change = (h["covered_sites"] + h["uncovered_sites"])[SETTLE * n :].reshape(-1, n) > 0
    if not np.all(change == change[:1]):
        raise ValueError("site transitions must recur at the same phases")
    u = (h["bend_J"] + h["twist_J"])[SETTLE * n :].reshape(-1, n)
    if (
        u.shape != change.shape
        or not np.isfinite(u).all()
        or not np.isfinite(factor)
        or factor <= 0
    ):
        raise ValueError("invalid work increments")
    return change[0], factor**2 * u


def partition(a, b, changed):
    """Time windows around crossings are descriptive, with circular endpoints."""
    if a.ndim != 2 or a.shape != b.shape or changed.shape != a.shape[1:] or changed.dtype != bool:
        raise ValueError("different phases or clocks")
    delta = b - a
    den = np.abs(delta).sum()
    n = len(changed)
    windows = []
    for radius in (0, 1, 5, 20):
        mask = np.logical_or.reduce([np.roll(changed, i) for i in range(-radius, radius + 1)])
        inside = delta[:, mask]
        windows.append(
            dict(
                radius_steps=radius,
                fraction_of_period=mask.mean(),
                mean_change_inside_J=inside.sum() / len(delta),
                mean_change_outside_J=delta[:, ~mask].sum() / len(delta),
                share_of_absolute_change=np.abs(inside).sum() / den if den else None,
            )
        )
    return dict(delta_mean_J=delta.sum() / len(delta), windows=windows, steps_per_period=n)


def trace(work, changed, lift, factor):
    """Bin only for display. Work includes all increments up to each boundary."""
    n = len(changed)
    c = np.c_[np.zeros(len(work)), np.cumsum(work, axis=1)]
    ids = np.rint(np.linspace(0, n, 257)).astype(int)
    cl = lift[SETTLE * n :].reshape(-1, n)
    if len(cl) != len(work):
        raise ValueError("inconsistent display lengths")
    return dict(
        phase_deg=ids * (360 / n),
        mean_cumulative_J=c[:, ids].mean(axis=0),
        change_phase_deg=(np.flatnonzero(changed) + 1) * (360 / n),
        scaled_phase_mean_CL=cl.mean(axis=0)[ids[1:] - 1] * factor,
    )


def mean_component(h, q, n, factor, work):
    """Remove each cycle's mean generalized load on an exactly closed orbit.

    Q is an endpoint traction. Average successive endpoints before averaging
    over the period, exactly as for virtual work. A steady load can change the
    phase trace but must do zero work over the complete mode orbit.
    """
    q = np.asarray(q)
    if (
        work.ndim != 2
        or work.shape[1] != n
        or not len(work)
        or q.ndim != 2
        or q.shape[0] != 1 + n * (SETTLE + len(work))
        or not q.shape[1]
        or not np.isfinite(q).all()
        or not np.isfinite(factor)
        or factor <= 0
    ):
        raise ValueError("expected complete closed motion and work")
    start = SETTLE * n
    d = q.shape[1]
    force = np.column_stack([h[f"Q{i}_Nm"] for i in range(d)])
    if len(force) != len(q) - 1 or not np.isfinite(force).all():
        raise ValueError("incomplete generalized forces")
    avg = 0.5 * (force[start - 1 : -1] + force[start:])
    load = factor * avg.reshape(len(work), n, d)
    motion = factor * np.diff(q[start:], axis=0).reshape(load.shape)
    _close(
        q[start::n],
        np.broadcast_to(q[start], (len(work) + 1, d)),
        "closed motion",
        atol=1e-15,
        rtol=0,
    )
    _close(
        work, np.einsum("ijk,ijk->ij", load, motion), "reconstructed work increments", atol=2.0e-15
    )
    bias = load.mean(axis=1)
    part = np.einsum("ik,ijk->ij", bias, motion)
    centered = np.einsum("ijk,ijk->ij", load - bias[:, None, :], motion)
    _close(centered + part, work, "mean split", atol=2.0e-15)
    _close(np.sum(part, axis=1), np.zeros(len(work)), "closed work of mean load", atol=2.0e-15)
    _close(centered.sum(axis=1), work.sum(axis=1), "mean-free work")

    def cumulative(w):
        return np.c_[np.zeros(len(w)), np.cumsum(w, axis=1)].mean(axis=0)

    mean, zero = cumulative(part), cumulative(centered)
    ids = np.rint(np.linspace(0, n, 257)).astype(int)
    return dict(
        scaled_cycle_mean_Q_Nm=bias,
        mean_load_cumulative_J=mean[ids],
        centered_cumulative_J=zero[ids],
        mean_load_peak_abs_J=abs(mean).max(),
        mean_load_peak_to_peak_J=np.ptp(mean),
        mean_load_net_J=part.sum(axis=1),
        centered_net_J=centered.sum(axis=1),
    )


def compare(base, run, factor, K):
    rows = []
    for a, b in zip(base["cycles"], run["cycles"]):
        if a["period"] != b["period"]:
            raise ValueError("mismatched cycles")
        A = _complex(a, "exterior")
        B = factor * _complex(b, "exterior")
        raw = b["exterior"]
        scaled = {k: v * factor**2 for k, v in raw.items()}
        _close(a["vortex"]["bending_J"], b["vortex"]["bending_J"] * factor**2, "reference work")
        rows.append(
            dict(
                period=b["period"],
                exterior=raw,
                scaled=scaled,
                load_change_compliance_norm=_norm(K, B - A) / _norm(K, A),
                nonharmonic=b["exterior_nonharmonic_fraction"],
                balance=b["balance"],
                vortex_difference=b["relative_error_compliance_norm"],
            )
        )
    if len(rows) != len(base["cycles"]) or len(rows) != len(run["cycles"]) or not rows:
        raise ValueError("one or more complete periods missing")
    return rows


def report(paths):
    ref = reference()
    items = sorted(
        paths,
        key=lambda x: float(json.loads((x / "case.json").read_text())["angle_deg"]),
        reverse=True,
    )
    if len(items) < 2:
        raise ValueError("need at least two amplitudes")
    result = []
    angles = set()
    for i, path in enumerate(items):
        row, source = completed(path, ref)
        cfg = row["settings"]
        if not i:
            cfg0, build, root, full = cfg, source, path, row
        factor = ratio(cfg0, cfg)
        angle = cfg["angle_deg"]
        if source != build or angle in angles:
            raise ValueError("use unique amplitudes with identical source and build")
        angles.add(angle)
        K = scaled_motion(root / "motion.npz", path / "motion.npz", factor)
        n = cfg["steps_per_period"]
        h = _history(path, cfg["beam"]["steps"])
        meta = json.loads((path / "metadata.json").read_text())
        sites = orbit_sites.predict(cfg, meta["reference"])
        orbit_sites.verify(sites, h)
        event, work = increments(h, n, factor)
        with np.load(path / "motion.npz", allow_pickle=False) as motion:
            components = mean_component(h, motion["q"], n, factor, work)
        if not i:
            event0, work0 = event, work
        cycles = compare(full, row, factor, K)
        _close(
            np.asarray([v["scaled"]["total_J"] for v in cycles]),
            work.sum(axis=1),
            "scaled net work",
        )
        result.append(
            dict(
                angle_deg=angle,
                scale=factor,
                cycles=cycles,
                crossing=orbit_sites.metrics(sites, n),
                changed_xyz=sites["sites"],
                comparison=partition(work0, work, event | event0),
                display=trace(work, event, h["CL"], factor),
                phase_work=components,
                summary=row["summary"],
                peak_power_error_W=row["peak_power_error_W"],
                sha256=row["sha256"],
            )
        )
    return dict(
        reference=ref,
        base=cfg0,
        source=build,
        runs=result,
        site_analysis_sha256=sha256(Path(orbit_sites.__file__)),
        audit_sha256=sha256(Path(__file__)),
    )


def table(study):
    lines = [
        "| Twist (°) | Sites | Work (µJ) | Scaled bending (µJ) | Scaled twist (µJ) | Scaled total (µJ) | Nonharmonic |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reversed(study["runs"]):
        q = r["cycles"]
        mean = np.mean([c["exterior"]["total_J"] for c in q]) * 1e6
        u, v, w = [
            np.mean([c["scaled"][k + "_J"] for c in q]) * 1e6
            for k in ("bending", "torsion", "total")
        ]
        h = np.mean([c["nonharmonic"] for c in q])
        lines.append(
            f"| {r['angle_deg']:.3f} | {r['crossing']['changing_sites']} | {mean:+.3f} | {u:+.3f} | {v:+.3f} | {w:+.3f} | {h:.2%} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="*")
    p.add_argument("--study", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.study:
        if a.folders or a.out:
            p.error("choose either a saved study or run folders with a new output")
        d = json.loads(a.study.read_text())
    else:
        if not a.out or a.out.exists():
            p.error("choose a new output")
        d = report(a.folders)
        save_json(a.out, d)
    print(table(d))


if __name__ == "__main__":
    main()
