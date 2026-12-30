"""Reconstruct sharp-wall site changes from prescribed triangle motion alone."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from terra.output import numeric_history, save_json, sha256
from terra.profile import sharp_skin
from tools.beam_orbit import checked_model, setup, trajectory
from tools.neutral_mode import reference

# Same infinitesimal translation as ASTRA's first tie break, in fine lattice units.
OFFSET = np.array([2.179e-10, 3.106e-10, 4.713e-10])


def rays(points, triangles, reach):
    """Potential lattice crossings for all admissible vertices in their boxes.

    A site outside all swept face boxes cannot change occupancy. Its vertical
    ray can still cross those faces, so candidate sites use the complete list
    of triangles that could ever intersect each ray, at any height.
    """
    lo = np.ceil((points - reach)[triangles].min(axis=1)).astype(int)
    hi = np.floor((points + reach)[triangles].max(axis=1)).astype(int)
    faces = {}
    possible = set()
    for j, (a, b) in enumerate(zip(lo, hi)):
        for xy in product(*(range(i, k + 1) for i, k in zip(a[:2], b[:2]))):
            faces.setdefault(xy, []).append(j)
            possible.update((*xy, z) for z in range(a[2], b[2] + 1))
    return faces, np.array(sorted(possible), int).reshape(-1, 3)


def crossings(p, x, y):
    """Return signed vertical crossings of oriented triangles above each (x,y)."""
    a = p[..., 0, :]
    b = p[..., 1, :] - a
    c = p[..., 2, :] - a
    d = b[..., 0] * c[..., 1] - b[..., 1] * c[..., 0]
    u = (x - a[..., 0]) * c[..., 1] - (y - a[..., 1]) * c[..., 0]
    v = b[..., 0] * (y - a[..., 1]) - b[..., 1] * (x - a[..., 0])
    side = np.sign(d)
    on = (d != 0) & (side * u >= 0) & (side * v >= 0) & (side * (u + v) < abs(d))
    z = a[..., 2] + np.divide(u * b[..., 2] + v * c[..., 2], d, out=np.zeros_like(d), where=on)
    return np.where(on, side, 0).astype(np.int8), z


def static_count(points, triangles, faces):
    """Count integer sites under outward top faces less those under bottoms."""
    q = np.array([(x, y, k) for (x, y), ids in faces.items() for k in ids], int)
    if not len(q):
        return 0
    x, y, k = q.T
    sign, z = crossings(points[triangles[k]], x, y)
    index = np.cumsum(np.r_[True, (np.diff(q[:, :2], axis=0) != 0).any(axis=1)]) - 1
    if np.any(np.bincount(index, weights=sign)):
        raise ValueError("open vertical ray in undeformed geometry")
    return int(sign @ np.floor(z))


def occupancy(points, triangles, shape, weights, faces, sites):
    """Evaluate winding above each candidate at each accepted instant."""
    if not len(sites):
        return np.zeros((len(weights), 0), dtype=bool)
    hit = np.array([(j, f) for j, (x, y, _) in enumerate(sites) for f in faces[x, y]], int)
    j, f = hit.T
    x, y, z = sites[j].T
    starts = np.flatnonzero(np.r_[True, np.diff(j) != 0])
    base = points[triangles[f]]
    modes = shape[:, triangles[f], :]
    chunks = []
    for chunk in np.array_split(weights, max(1, int(np.ceil(len(weights) * len(hit) / 40000)))):
        p = base + np.einsum("ti,ifjk->tfjk", chunk, modes)
        signs, heights = crossings(p, x, y)
        if np.any(np.add.reduceat(signs, starts, axis=1)):
            raise ValueError("open vertical ray in prescribed geometry")
        winding = np.add.reduceat(signs * (heights > z), starts, axis=1)
        if not ((winding == 0) | (winding == 1)).all():
            raise ValueError("inconsistent outward surfaces")
        chunks.append(winding.astype(bool))
    return np.concatenate(chunks)


def changes(points, triangles, shape, weights, reach):
    """Count each direction separately, including simultaneous exchanges."""
    if len(weights) == 0 or np.any(weights[0]) or not np.isfinite(weights).all():
        raise ValueError("start from the reference geometry and supply finite coordinates")
    if np.any(reach < 0) or not np.isfinite(reach).all():
        raise ValueError("invalid motion bound")
    faces, sites = rays(points, triangles, reach)
    n = static_count(points, triangles, faces)
    mask = occupancy(points, triangles, shape, weights, faces, sites)
    delta = np.diff(mask.astype(np.int8), axis=0)
    covered = (delta > 0).sum(axis=1)
    uncovered = (delta < 0).sum(axis=1)
    return dict(
        solid_sites=n + np.cumsum(covered - uncovered),
        covered_sites=covered,
        uncovered_sites=uncovered,
        sites=sites[np.any(delta != 0, axis=0)],
        candidates=len(sites),
        fixed=n,
    )


def predict(settings, ref):
    """Vertical rays are independent of the native nine-direction link search."""
    c, d, m = checked_model(settings, ref)
    if c.wall != "sharp" or settings.get("pilot"):
        raise ValueError("need a full sharp-wall orbit")
    expected = setup(
        ref,
        "sharp",
        c.cells_per_chord,
        settings["angle_deg"],
        cycles=settings["periods_scored"],
        offset=c.offset_dx,
        threads=c.threads,
        lattice=settings["nominal_lattice_speed"],
        directional=settings.get("directional", False),
        fine_box=c.fine_box,
    )
    if settings != expected:
        raise ValueError("changed clock, structure or mesh")
    s = sharp_skin(m, c)
    points = (s.reference - c.flow_options["origin"]) / c.dx + OFFSET
    mode = np.asarray(ref["q_real"]) + 1j * np.asarray(ref["q_imag"])
    angle = settings["angle_deg"]
    shape = d.phi[:, s.ids] / c.dx
    displacement = np.einsum("i,ijk->jk", mode, shape)
    reach = np.deg2rad(angle) * abs(displacement) + 2e-13
    n = settings["steps_per_period"]
    q, _, _ = trajectory(ref, angle, n, 3 * n)
    raw = changes(points, s.triangles, shape, q, reach)
    # Constant-amplitude motion repeats exactly at the native endpoints.
    row = {}
    for name in ("covered_sites", "uncovered_sites", "solid_sites"):
        a = raw[name]
        row[name] = np.r_[a[: 2 * n], np.tile(a[-n:], c.steps // n - 2)]
    return dict(raw, **row)


def metrics(d, n):
    c = d["covered_sites"][-n:]
    u = d["uncovered_sites"][-n:]
    s = d["solid_sites"][-n:]
    return dict(
        stationary=d["fixed"],
        candidates=d["candidates"],
        changing_sites=len(d["sites"]),
        min_solid=int(s.min()),
        max_solid=int(s.max()),
        covered=int(c.sum()),
        uncovered=int(u.sum()),
        steps_with_change=int(np.count_nonzero(c + u)),
    )


def verify(d, h):
    for k in ("covered_sites", "uncovered_sites", "solid_sites"):
        if not np.array_equal(d[k], h[k]):
            raise ValueError("mismatched " + k)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--levels", nargs="+", type=int, default=[16, 24, 32])
    p.add_argument("--angles", nargs="+", type=float, default=[0.05])
    p.add_argument("--offset", type=float, default=0)
    p.add_argument("--check", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out and a.out.exists():
        p.error("choose a new output file")
    ref = reference()
    rows = []
    cases = []
    if a.check:
        for folder in a.check:
            settings = json.loads((folder / "case.json").read_text())
            meta = json.loads((folder / "metadata.json").read_text())
            status = json.loads((folder / "status.json").read_text())
            if status["status"] != "complete" or status["samples"] != settings["beam"]["steps"]:
                raise ValueError("incomplete orbit")
            for k in ("q_real", "q_imag", "speed_m_s", "frequency_Hz"):
                if not np.allclose(ref[k], meta["reference"][k], rtol=1e-8, atol=1e-13):
                    raise ValueError("different reference orbit")
            cases.append((settings, meta["reference"], folder))
    else:
        for level, angle in product(a.levels, a.angles):
            cases.append((setup(ref, "sharp", level, angle, offset=a.offset), ref, None))
    for c, r, folder in cases:
        d = predict(c, r)
        row = metrics(d, c["steps_per_period"])
        if folder is not None:
            file = folder / "history.csv"
            h = numeric_history(file)
            if not np.array_equal(h["step"], np.arange(1, len(h) + 1)):
                raise ValueError("unexpected step sequence")
            verify(d, h)
            row.update(history_sha256=sha256(file), case_sha256=sha256(folder / "case.json"))
        print(c["beam"]["cells_per_chord"], c["angle_deg"], c["beam"]["offset_dx"], row, flush=True)
        rows.append(dict(row, settings=c, changed_xyz=d["sites"]))
    if a.out:
        save_json(a.out, dict(reference=ref, rows=rows, analysis_sha256=sha256(Path(__file__))))


if __name__ == "__main__":
    main()
