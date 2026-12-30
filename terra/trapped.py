"""Identify face-connected, unassigned interior air spaces in a physical cut."""

from __future__ import annotations

from math import prod
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.sparse.csgraph import connected_components

from .cavity import _boundary
from .topology import face_graph

# Same right-handed ordering as mesh._assemble. Work locally even when an
# irregular chamber has a large bounding box with few occupied elements.
_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)


def logical_cells(p, shape):
    """Hexes of one chamber in original structural node numbering."""
    ijk = np.column_stack(np.unravel_index(p.element_ids(shape), shape))
    ids = ijk[:, None, :] + _CORNERS
    return np.ravel_multi_index(ids.transpose(2, 0, 1), np.add(shape, 1))


def _bounds(ids, shape):
    ijk = np.unravel_index(ids, shape)
    return tuple(int(x.min()) for x in ijk), tuple(int(x.max()) + 1 for x in ijk)


def check_region(p, shape):
    """Require one sealed pressure field without point or edge connections."""
    if p.cell_ids[-1] >= prod(shape) or _bounds(p.cell_ids, shape) != p.cells:
        raise ValueError("pocket cell_ids must lie within the mesh and exactly span cells")
    cells = logical_cells(p, shape)
    if connected_components(face_graph(cells), directed=False, return_labels=False) != 1:
        raise ValueError("pocket cell_ids must form a single face-connected region")
    _boundary(cells)


def touches(p, other, shape):
    """Sharing even one node would leave less than one complete cell of wall."""
    if p.cell_ids is None:
        p, other = other, p
    if other.cell_ids is not None:
        return np.intersect1d(logical_cells(p, shape), logical_cells(other, shape)).size > 0
    ijk = np.column_stack(np.unravel_index(p.cell_ids, shape))
    start, end = np.asarray(other.cells)
    return ((ijk >= start - 1) & (ijk <= end)).all(axis=1).any()


def fill_case(config, design, *, rho=1.2, sound=343.0, pressure=0.0):
    """Writable wing configuration with independent acoustic fluid in every extra void.

    The new configuration fully describes this frozen cut. A new shape needs
    a fresh call on the original configuration. Explicit dry chambers stay dry.
    """
    from .pockets import masks
    from .wing import WingCase, _cut_at_incidence

    if config.get("kind") != "wing":
        raise ValueError("expected a physical wing case")
    case = WingCase(**{k: v for k, v in config.items() if k != "kind"})
    with np.load(Path(design) / "binary.npz", allow_pickle=False) as data:
        mesh = _cut_at_incidence(case, design, case.structural_geometry, data)
    free = ~masks(case)[0]
    free[mesh.cell_ids] = False
    components, count = label(free.reshape(case.shape))
    if not count:
        raise ValueError("no unassigned closed voids in this wing design")
    patches = list(config.get("pockets", ()))
    names = {p.name for p in case.pockets}
    for i in range(1, count + 1):
        ids = np.flatnonzero(components.ravel() == i)
        # Use a stable name based on the smallest original cell ID. Do not
        # reuse the same history columns as any prescribed chamber.
        name = f"gas{ids[0]}"
        if name in names:
            raise ValueError(f"rename the existing pocket {name} before filling")
        patches.append(
            dict(
                name=name,
                cells=[list(x) for x in _bounds(ids, case.shape)],
                cell_ids=ids.tolist(),
                rho_kg_m3=rho,
                sound_m_s=sound,
                initial_Pa=pressure,
            )
        )
    result = dict(config, pockets=patches)
    filled = WingCase(**{k: v for k, v in result.items() if k != "kind"})
    voids, walls = masks(filled)
    if (
        not np.array_equal(np.flatnonzero(~voids), mesh.cell_ids)
        or not np.isin(np.flatnonzero(walls), mesh.cell_ids).all()
    ):
        raise ValueError("new chambers do not reproduce the original retained solid")
    return result
