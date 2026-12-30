"""Detect and repair edge and corner contacts of material in a Hex8 envelope.

The design volume is a conforming mesh. A physical cut selects whole cells.
The quad boundary must have exactly two opposing faces along each edge and
a *single* circular fan at each vertex. Global connectivity is insufficient.
"""

from __future__ import annotations

import warnings
from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import connected_components

from .mesh import boundary_faces
from .topology import face_graph


def inspect(cells):
    """Report boundary singularities in the input node numbering.

    Check each boundary vertex with proper incident edges for multiple
    circles in its link. At such a vertex the incident surface patches
    touch only at the vertex. Bad edges include orientation defects.
    """
    a = np.asarray(cells)
    if a.dtype.kind not in "iu" or a.size == 0 or np.any(a < 0):
        raise ValueError("require nonempty Hex8 connectivity with nonnegative node IDs")
    faces = boundary_faces(a)
    if not len(faces):
        raise ValueError("solid has no boundary")
    incoming = defaultdict(dict)
    edges = defaultdict(list)
    for face in faces.tolist():
        for i, p in enumerate(face):
            prev, q = face[i - 1], face[(i + 1) % 4]
            edges[min(p, q), max(p, q)].append(p)
            incoming[p][prev] = q
    bad = [(p, q) for (p, q), r in edges.items() if len(r) != 2 or r[0] == r[1]]
    skip = {i for edge in bad for i in edge}
    isolated = []
    for vertex, ring in incoming.items():
        if vertex in skip:
            continue
        start = next(iter(ring))
        current = start
        for length in range(1, len(ring) + 1):
            current = ring[current]
            if current == start:
                if length < len(ring):
                    isolated.append(vertex)
                break
    return dict(
        manifold=not (bad or isolated),
        faces=len(faces),
        bad_edges=sorted([list(pair) for pair in bad]),
        split_vertices=sorted(isolated),
    )


def _within_budget(opt, kept):
    """Use the same physical tolerance before and after projection."""
    return opt.budget.within(kept)


def _projection(opt, kept, required, first, max_rounds):
    """Find the minimum weighted change satisfying the observed local constraints.

    Binary variables select original cells, with a physically weighted
    disagreement cost favoring changes at intermediate SIMP density. Each
    rejected star forbids that exact local occupancy in later solves. This
    avoids enumerating all boundary configurations of an unstructured mesh.
    """
    cells = opt.base.cells
    n = len(cells)
    weights = opt.budget.weights
    unit_cost = weights / weights.mean()
    budget = opt.budget.fraction * unit_cost.sum()
    density = opt.density
    cost = unit_cost * np.where(kept, -(0.25 + density), 1.25 - density)
    bounds = Bounds(required.astype(float), (~opt.void).astype(float))
    graph = face_graph(cells).tocsr()
    # The prescribed cells share a supported load path in the physical design.
    anchors = np.flatnonzero(required)
    if not len(anchors):
        raise ValueError("boundary repair requires a protected attachment")
    anchor = anchors[0]
    incidence = defaultdict(set)
    for j, cell in enumerate(cells.tolist()):
        for i in cell:
            incidence[i].add(j)
    rows = []
    low = []
    high = []

    def add(ids, values, lo=-np.inf, hi=np.inf):
        rows.append(sparse.csr_matrix((values, (np.zeros(len(ids), dtype=int), ids)), shape=(1, n)))
        low.append(lo)
        high.append(hi)

    add(np.arange(n), unit_cost, hi=budget)
    current, check = kept, first
    forbidden = set()
    for step in range(max_rounds + 1):
        # The cells sharing the edge (or vertex) determine all faces in
        # its link. No edit outside this set could resolve the violation.
        stars = [incidence[p] & incidence[q] for p, q in check["bad_edges"]]
        stars.extend(incidence[p] for p in check["split_vertices"])
        for star in stars:
            ids = np.array(sorted(star), dtype=int)
            state = current[ids]
            key = (tuple(ids), tuple(state))
            if key in forbidden:
                raise ValueError("boundary repair repeated an excluded cell pattern")
            forbidden.add(key)
            add(ids, np.where(state, -1.0, 1.0), lo=1.0 - state.sum())
        active = np.flatnonzero(current)
        count, labels = connected_components(graph[active][:, active], directed=False)
        root = labels[np.searchsorted(active, anchor)]
        if count == 1 and check["manifold"] and _within_budget(opt, current):
            return current, check, step, len(rows) - 1
        if step == max_rounds:
            break
        for component in range(count):
            if component == root:
                continue
            # Retaining any of a disconnected part requires a path across
            # the current outer ring. Otherwise all of its cells must go.
            part = active[labels == component]
            neighbors = np.setdiff1d(graph[part].indices, part)
            add(
                np.r_[part, neighbors],
                np.r_[-np.ones(len(part)), np.full(len(neighbors), len(part))],
                lo=0.0,
            )
        constraints = LinearConstraint(sparse.vstack(rows, format="csc"), low, high)
        with warnings.catch_warnings():
            # scipy forwards the single-thread setting to HiGHS.
            warnings.filterwarnings(
                "ignore", message=r"Unrecognized options detected.*threads", category=RuntimeWarning
            )
            fit = milp(
                cost,
                integrality=np.ones(n),
                bounds=bounds,
                constraints=constraints,
                options={"mip_rel_gap": 0.0, "threads": 1},
            )
        if not fit.success:
            raise ValueError(
                f"no manifold cut found within {opt.budget.kind}, protected and void constraints: "
                + fit.message
            )
        current = fit.x > 0.5
        if (
            not np.all(current[required])
            or current[opt.void].any()
            or not _within_budget(opt, current)
        ):
            raise ValueError("unsatisfied boundary repair constraints")
        check = inspect(cells[current])
    raise ValueError("boundary repair did not converge within the iteration limit")


def project(opt, binary, bridges=(), *, boundary="repair", max_rounds=128):
    """Check a cut and optionally repair under the same physical cap.

    Repair and require enforce the cap even for an initially closed mesh.
    Historical volume audit inspects the boundary only. A mass limit
    always applies. No policy rewrites SIMP densities.
    """
    if boundary not in ("repair", "audit", "require"):
        raise ValueError("boundary must be repair, require or audit")
    kept = np.zeros(len(opt.base.cells), dtype=bool)
    kept[binary.cells] = True
    check = inspect(opt.base.cells[kept])
    record = dict(
        policy=boundary,
        before=check,
        after=check,
        iterations=0,
        constraints=0,
        added_cell_ids=[],
        removed_cell_ids=[],
    )
    if boundary == "audit":
        if opt.budget.is_mass and not _within_budget(opt, kept):
            raise ValueError("physical cut exceeds the mass budget")
        return binary, record
    required = opt.solid.copy()
    ids = np.asarray(bridges)
    if ids.ndim != 1 or (
        ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(kept))
    ):
        raise ValueError("bridges must list valid original cell IDs")
    required[ids.astype(np.intp)] = True
    if not kept[required].all() or kept[opt.void].any():
        raise ValueError("physical cut changed protected or void cells")
    if check["manifold"] and _within_budget(opt, kept):
        return binary, record
    if boundary == "require":
        if not check["manifold"]:
            raise ValueError("physical cut has a non-manifold edge or vertex")
        raise ValueError(f"physical cut exceeds the {opt.budget.kind} budget")
    mask, final, iterations, n = _projection(opt, kept, required, check, max_rounds)
    result = opt.cut(mask)
    if len(result.dropped) or not final["manifold"]:
        raise ValueError("manifold projection lost structural support")
    record.update(
        after=final,
        iterations=iterations,
        constraints=n,
        added_cell_ids=np.flatnonzero(mask & ~kept).tolist(),
        removed_cell_ids=np.flatnonzero(kept & ~mask).tolist(),
    )
    return result, record
