"""One-step imprint of a rest-pressure perturbation on a fixed sharp hydrofoil.

    python -m tools.hydro_impulse --out hydro-impulse.json
    python -m tools.hydro_impulse --check-astra --runs runs --out measured.json

The default geometry calculation uses no flow solver. The optional two-step
check uses only a fresh, temporary quiescent checkpoint. Existing release
files are read only for the size of the last rigid mass correction. No
unsteady flow, actual force bias or accumulating pressure error is predicted.
See docs/hydro-skin.md for derivation and limits.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from terra.hydrofoil import Hydrofoil, MirrorBoundary, specimen, surface
from terra.output import save_json, sha256
from terra.wing import astra_module
from tools.hydrofoil import configurations

CASES = ("moving-8", "moving", "moving-24", "moving-24-skin", "moving-24-minus", "moving-24-plus")
COUNTS = ("sites", "links", "solid_sites", "fallback_links")

HALF = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
    ]
)
C = np.stack([HALF, -HALF], axis=1).reshape(-1, 3)
W = np.where(np.sum(C**2, axis=1) == 1, 1 / 18, 1 / 36)


def intersect(T, d):
    """Project triangles along a lattice vector. Each integer pair in
    that plane labels one grid line. Classify the incident site by the
    orientation of the projected triangle at the intersection.
    """
    axis = int(np.argmax(d))
    i, j, k = axis, (axis + 1) % 3, (axis + 2) % 3
    projected = T[:, :, [j, k]] - T[:, :, i, None] * d[[j, k]]
    a, b, c = projected.transpose(1, 0, 2)
    b, c = b - a, c - a
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    eps = 2e-12
    lo = np.ceil(projected.min(axis=1) - eps).astype(int)
    hi = np.floor(projected.max(axis=1) + eps).astype(int)
    dim = hi - lo + 1
    counts = np.where(abs(det) > eps, dim.prod(axis=1), 0)
    f = np.repeat(np.arange(len(T)), counts)
    t = np.arange(len(f)) - np.repeat(np.cumsum(counts) - counts, counts)
    uv = lo[f].copy()
    uv[:, 0] += t // dim[f, 1]
    uv[:, 1] += t % dim[f, 1]
    x, y = (uv - a[f]).T
    u = (x * c[f, 1] - y * c[f, 0]) / det[f]
    v = (y * b[f, 0] - x * b[f, 1]) / det[f]
    valid = (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
    uv, f, u, v = uv[valid], f[valid], u[valid], v[valid]
    h = (T[f, :, i] * np.column_stack([1 - u - v, u, v])).sum(axis=1)
    lower = np.floor(h).astype(int)
    reverse = det[f] > 0
    site = (lower + reverse)[:, None] * d
    site[:, [j, k]] += uv
    q = np.where(reverse, lower + 1 - h, h - lower)
    return site, reverse, q


def cut_links(points, triangles, cfg):
    """Rebuild and independently classify cut links. One sign per directed link."""
    shape = cfg["shape"]
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    T = ((points - cfg["origin"]) / cfg["dx"])[triangles]
    if not np.all((T >= 2.5) & (T <= np.asarray(shape) - 3.5)):
        raise ValueError("closed hydrofoil must stay clear of all seams")
    hits = []
    for i, d in enumerate(HALF):
        x, reverse, q = intersect(T, d)
        sites = x @ stride
        directions = 2 * i + reverse.astype(int)
        if i == 2:
            # Infer occupancy independently of population values by z winding.
            increments = np.zeros(np.prod(shape), np.int8)
            ids = sites + (~reverse).astype(int)
            ids = np.unique(np.column_stack([ids, reverse]), axis=0)
            np.add.at(increments, ids[:, 0], 1 - 2 * ids[:, 1])
            levels = np.cumsum(increments.reshape(-1, shape[2]), axis=1, dtype=np.int16)
            if levels.min() != 0 or levels.max() != 1 or levels[:, -1].any():
                raise ValueError("z ray winding")
            solid = levels.ravel().astype(bool)
        hits.append(np.column_stack([sites, directions, q]))
    idx, dirs, q = np.vstack(hits).T
    idx, dirs = idx.astype(int), dirs.astype(int)
    # A link may meet the wall twice. At each exterior origin keep the
    # closest hit. A second exterior endpoint receives its own reflection.
    order = np.argsort(q)
    order = order[~solid[idx[order]]]
    key, keep = np.unique(18 * idx[order] + dirs[order], return_index=True)
    q = q[order[keep]]
    idx, dirs = key // 18, key % 18
    d = C[dirs]
    if not np.all(solid[idx + d @ stride] | np.isin(18 * (idx + d @ stride) + (dirs ^ 1), key)):
        raise ValueError("asymmetric link")
    # A fallback short link geometrically lacks an ordinary donor.
    obstructed = (q < 0.5) & np.isin(18 * idx + (dirs ^ 1), key)
    on_wall = np.isin(idx - d @ stride, idx)
    if np.any((q < 0.5) & ~obstructed & solid[idx - d @ stride]):
        raise ValueError("interior donor")
    return idx, dirs, q, on_wall, obstructed, int(solid.sum())


def evaluate(points, triangles, cfg):
    """Quiescent one-step response per unit pressure coefficient."""
    nfoils, area, scale = 2, 0.08 * 0.14, 0.08
    idx, dirs, q, cut_donor, fallback, nsolid = cut_links(points, triangles, cfg)
    d = C[dirs]
    weights = W[dirs]
    # At t+1 the old reflection is unperturbed. The Zhao-Yong average
    # therefore halves the newly reflected *increment* for every link.
    f = weights
    g = np.where((q < 0.5) & ~fallback, 2 * q * f + (1 - 2 * q) * f * cut_donor, f)
    transfer = (f + 0.5 * g)[:, None] * d
    short = (q < 0.5) & ~fallback & ~cut_donor
    reduced = np.where(short, q - 0.5, 0)[:, None] * weights[:, None] * d
    # Evaluate SI moments about a quarter nominal chord on the z=0 line.
    h = cfg["dx"]
    x = np.stack(np.unravel_index(idx, cfg["shape"]), axis=1)
    arm = cfg["origin"] + h * (x + q[:, None] * d) - [scale / 4, 0, 0]
    arm /= scale

    def wrench(force):
        return np.r_[force.sum(axis=0), np.cross(arm, force).sum(axis=0)]

    if not np.allclose(wrench(transfer), wrench(reduced), atol=5e-10, rtol=0.0):
        raise ValueError("failed discrete force/moment cancellation")
    gain = 3 * h * h / (nfoils * area) * wrench(reduced)
    sites = np.unique(idx)
    return dict(
        sites=len(sites),
        links=len(idx),
        solid_sites=nsolid,
        fallback_links=int(fallback.sum()),
        short_donor=int(short.sum()),
        CD_CL_CMy_per_Cp=gain[[0, 2, 4]].tolist(),
    ), sites


def geometry(name):
    """Undeformed span pair, cropped on integer spacings to save memory."""
    if name not in CASES:
        raise ValueError("expected a matched hydrofoil configuration")
    c = Hydrofoil(**{k: v for k, v in configurations()[name].items() if k != "kind"})
    skin = surface(c, specimen(c))
    wall = MirrorBoundary(SimpleNamespace(step=1), skin, skin.reference)
    points = wall.positions(skin.reference)
    cfg = c.flow_options
    x = (points - cfg["origin"]) / c.dx
    # Integer offsets preserve all relative intersection fractions. Keep
    # five full lattice intervals clear of the periodic seams in all axes.
    base = np.floor(x.min(axis=0)).astype(int) - 5
    size = np.ceil(x.max(axis=0)).astype(int) + 6 - base
    cfg.update(
        origin=(np.array(cfg["origin"]) + base * c.dx).tolist(),
        shape=size.tolist(),
        boundary="periodic",
        ramp_steps=0,
        velocity=[0.0, 0.0, 0.0],
        threads=1,
    )
    return points, wall.triangles, cfg


def compare_counts(result, native):
    for key in COUNTS:
        if result[key] != native[key]:
            raise ValueError(f"{key} expected {native[key]}, got {result[key]}")


def stimulus(points, triangles, cfg, sites, result):
    """Insert signed rest mass immediately before one collision.

    Only a temporary, freshly created ASTRA quiescent state is used. The
    stored D3Q19 rest population does not stream and does not enter any
    stationary bounce-back formula. Adding to it before the first step is
    equivalent to adding the same amount at the native correction stage.
    """
    flow_class = astra_module().Flow
    h, dt, rho = cfg["dx"], cfg["dt"], cfg["rho"]
    size = tuple(cfg["shape"])
    ijk = np.column_stack(np.unravel_index(sites, size))
    v = np.zeros_like(points)
    errors = np.zeros(4)
    with tempfile.TemporaryDirectory() as tmp:
        rest = Path(tmp) / "rest.npz"
        staged = Path(tmp) / "stimulus.npz"
        with flow_class(**cfg) as flow:
            flow.set_surface(points, triangles)
            flow.save(rest)
        with np.load(rest, allow_pickle=False) as archive:
            data = dict(archive)
        state = data["state"]
        if state.shape != (20, *size) or state.dtype != np.float64 or not state.flags.c_contiguous:
            raise ValueError("this check requires the D3Q19 state with populations first")
        f = state[0].reshape(-1)
        y = f[sites].copy()
        if not np.allclose(y, 1 / 3, rtol=0, atol=1e-14):
            raise ValueError("expected the quiescent rest population")
        for dp in (-50.0, 50.0):
            f[sites] = y + 3 * dp * (dt / h) ** 2 / rho
            np.savez(staged, **data)
            with flow_class.load(staged) as flow:
                reaction0 = flow.trial_surface(points, v)
                flow.commit()
                compare_counts(result, flow.diagnostics())
                obs = flow.probes(ijk)
                reaction1 = flow.trial_surface(points, v)
                flow.commit()
                fx, fz = reaction1.sum(axis=0)[[0, 2]]
                moment = np.cross(points - [0.02, 0.0, 0.0], reaction1).sum(axis=0)[1]
                gain = np.array([fx, fz, moment / 0.08]) / (2 * dp * 0.08 * 0.14)
                errors = np.maximum(
                    errors,
                    [
                        np.max(abs(reaction0)),
                        np.max(abs(obs["pressure"] - dp)),
                        np.max(abs(obs["velocity"])),
                        np.max(abs(gain - result["CD_CL_CMy_per_Cp"])),
                    ],
                )
    if not np.all(errors < [1e-11, 1e-7, 1e-11, 1e-8]):
        raise ValueError(f"staged pressure check failed {errors}")
    return dict(zip(("nodal_N", "pressure_Pa", "velocity_m_s", "gain"), errors))


def observation(root, name, points, triangles, result):
    """Scale the quiescent sensitivity by one archived correction size."""
    folder = root / ("hydro-" + name)

    def read(stem):
        return json.loads((folder / (stem + ".json")).read_text())

    if not (folder / "status.json").is_file() or read("status").get("status") != "complete":
        print(f"no complete record for {folder}, reporting geometry only", file=sys.stderr)
        return None
    ui = read("metadata")
    case = read("case")
    n = case["threads"]
    if (
        case != configurations(n, n, n)[name]
        or ui["mirrored_specimens"] != 2
        or ui["case_sha256"] != sha256(folder / "case.json")
    ):
        raise ValueError("wrong hydrofoil geometry or operating point")
    path = folder / "release.npz"
    if sha256(path) != ui["release_sha256"]:
        raise ValueError("changed release checkpoint")
    with np.load(path, allow_pickle=False) as z:
        if not (
            np.allclose(z["surface_points"], points, rtol=0, atol=1e-13)
            and np.array_equal(z["surface_triangles"], triangles)
        ):
            raise ValueError("changed fluid surface")
        meta = json.loads(z["metadata"].item())
    cfg, last = meta["config"], meta["last"]
    expected = Hydrofoil(**{k: v for k, v in case.items() if k != "kind"}).flow_options
    if (
        any(cfg[k] != v for k, v in json.loads(json.dumps(expected)).items())
        or cfg != ui["astra"]
        or any(cfg.get(k, 0) for k in ("gust_amplitude", "gust_frequency", "gust_cycles"))
        or last["step"] != case["rigid_steps"]
        or meta["periodic_y"]
    ):
        raise ValueError("not the matched rigid checkpoint")
    compare_counts(result, last)
    dp = last["wall_mass_correction"] / (3 * cfg["dx"] * cfg["dt"] ** 2 * last["sites"])
    return dict(
        release_sha256=ui["release_sha256"],
        rest_pressure_Pa=dp,
        at_rest_CD_CL_CMy=np.array(result["CD_CL_CMy_per_Cp"]) * dp / 500,
    )


def study(name, *, check_astra=False, root=None):
    points, triangles, cfg = geometry(name)
    result, sites = evaluate(points, triangles, cfg)
    row = dict(control=name, cropped_shape=cfg["shape"], **result)
    if check_astra:
        row["native_max_errors"] = stimulus(points, triangles, cfg, sites, result)
    if root is not None:
        row["measurement_scale"] = observation(root, name, points, triangles, result)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--check-astra",
        action="store_true",
        help="perform two separate two-step pressure tests per grid",
    )
    p.add_argument("--runs", type=Path, help="also scale by archived rigid mass corrections")
    args = p.parse_args()
    rows = [study(name, check_astra=args.check_astra, root=args.runs) for name in CASES]
    save_json(args.out, rows)


if __name__ == "__main__":
    main()
