"""Compare two exterior grids driven by exactly the same structural motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.beam_orbit import PILOT, SETTLE
from tools.beam_orbit_audit import _complex, _history, _norm, completed
from tools.neutral_mode import reference


def _read(path):
    return json.loads(path.read_text())


def compatible(a, b):
    """Only the grid extent may differ. Keep every other setting, including the clock."""
    beam = dict(b["beam"])
    box = beam.pop("fine_box", None)
    if a != dict(b, beam=beam) or not box or "fine_box" in a["beam"]:
        raise ValueError("require uniform then local, changing only fine_box")
    return box


def _uniform_source(code):
    code = dict(code)
    astra = dict(code["astra_sha256"])
    if not astra.pop("refined_les.py", None):
        raise ValueError("missing local grid source")
    return dict(code, astra_sha256=astra)


def bridge(a, b, path, settings, pilots):
    """Guard a driver change with a byte comparison on an identical uniform startup."""
    other = _uniform_source(b)
    if a["astra_sha256"] != other["astra_sha256"]:
        raise ValueError("different ASTRA sources or builds")
    if not pilots:
        if a != other:
            raise ValueError("different Terra sources require both uniform pilots")
        return None
    if len(pilots) != 2 or len(set(p.resolve() for p in pilots)) != 2:
        raise ValueError("need two distinct uniform pilots")
    expected = dict(settings, pilot=True, beam=dict(settings["beam"], steps=PILOT, snapshots=2))
    for p, source in zip(pilots, (a, other)):
        meta = _read(p / "metadata.json")
        status = _read(p / "status.json")
        if (
            status["status"] != "complete"
            or status["samples"] != PILOT
            or _read(p / "case.json") != expected
            or any(meta[k] != val for k, val in source.items())
        ):
            raise ValueError("pilot configuration, source or length mismatch")
    fingerprints = {}
    for title in ("history.csv", "case.json", "motion.npz", "summary.json"):
        digest = sha256(pilots[0] / title)
        if digest != sha256(pilots[1] / title):
            raise ValueError(f"uniform startup differs in {title}")
        fingerprints[title] = digest
    prefix = (pilots[0] / "history.csv").read_bytes()
    with (path / "history.csv").open("rb") as handle:
        if len(prefix.splitlines()) != PILOT + 1 or handle.read(len(prefix)) != prefix:
            raise ValueError("startup differs from full uniform history")
    return dict(steps=PILOT, sha256=fingerprints)


def motion(a, b):
    """Include dry and displaced inertia, all endpoints and saved force times."""
    keys = ("q", "v", "a", "step", "points", "K", "M", "M_displaced")
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        for k in keys:
            if not np.array_equal(x[k], y[k]):
                raise ValueError(f"motion differs in {k}")
        return x["K"]


def relative(a, b):
    den = np.linalg.norm(a)
    if not np.isfinite(den) or den <= 0 or not np.all(np.isfinite(b)):
        raise ValueError("undefined waveform comparison")
    return np.linalg.norm(b - a) / den


def waveform(a, b):
    """Distinguish a static bias from a change in time-dependent forcing."""
    u, v = a - a.mean(), b - b.mean()
    error = relative(a, b)
    centered = relative(u, v) if np.any(u) else None
    return dict(
        uniform_mean=a.mean(),
        local_mean=b.mean(),
        uniform_std=u.std(),
        local_std=v.std(),
        relative_error=error,
        centered_relative_error=centered,
    )


def compare(a, b, K):
    """Match periods individually. Normalize close-to-neutral work by a nonzero work scale."""
    if a["period"] != b["period"]:
        raise ValueError("mismatched cycle")
    x, y = (_complex(r, "exterior") for r in (a, b))
    den = _norm(K, x)
    scale = abs(a["vortex"]["bending_J"])
    if not (den > 0 and scale > 0):
        raise ValueError("degenerate load or work scale")
    delta = {k: b["exterior"][k] - v for k, v in a["exterior"].items()}
    return dict(
        period=a["period"],
        change_J=delta,
        change_over_abs_reference_bending=delta["total_J"] / scale,
        load_change_compliance_norm=_norm(K, y - x) / den,
    )


def report(uniform, local, pilots=()):
    ref = reference()
    a, x = completed(uniform, ref)
    b, y = completed(local, ref)
    settings = a["settings"]
    box = compatible(settings, b["settings"])
    startup = bridge(x, y, uniform, settings, pilots)
    K = motion(uniform / "motion.npz", local / "motion.npz")
    n = settings["steps_per_period"]
    steps = settings["beam"]["steps"]
    h, g = (_history(path, steps) for path in (uniform, local))
    use = slice(SETTLE * n, None)
    deltas = [compare(ra, rb, K) for ra, rb in zip(a["cycles"], b["cycles"])]
    # Both inertial returns are equal and cancel in the difference.
    ua = (h["bend_J"] + h["twist_J"])[use]
    ub = (g["bend_J"] + g["twist_J"])[use]
    den = np.abs(ua).sum()
    if not den > 0:
        raise ValueError("no work increments")
    total = sum(r["change_J"]["total_J"] for r in deltas)
    if abs(total - (ub - ua).sum()) > 1e-13:
        raise ValueError("cycle and step work differ")
    for row in (a, b):
        row.pop("trace")
    return dict(
        reference=ref,
        settings=settings,
        fine_box=box,
        runs=dict(uniform=a, local=b),
        sources=dict(uniform=x, local=y),
        uniform_pilots=startup,
        audit_sha256=sha256(Path(__file__)),
        cycles=deltas,
        waveforms={k: waveform(h[k][use], g[k][use]) for k in ("CL", "CD")},
        work_change_mean_J=total / len(deltas),
        sum_abs_work_change_over_abs_uniform_raw=np.abs(ub - ua).sum() / den,
        sum_work_change_over_abs_uniform_raw=total / den,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uniform", type=Path)
    p.add_argument("local", type=Path)
    p.add_argument("--uniform-pilots", type=Path, nargs=2)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("use a new path")
    save_json(a.out, report(a.uniform, a.local, a.uniform_pilots))


if __name__ == "__main__":
    main()
