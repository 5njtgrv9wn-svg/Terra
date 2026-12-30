"""Conforming Hex8 meshes. Lengths are in metres, with right-handed axes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interface import Interface

# Corner order follows VTK_HEXAHEDRON. CCW as viewed from outside the solid.
SIDES = {
    "i-": (0, 4, 7, 3),
    "i+": (1, 2, 6, 5),
    "j-": (0, 1, 5, 4),
    "j+": (3, 7, 6, 2),
    "k-": (0, 3, 2, 1),
    "k+": (4, 5, 6, 7),
}


@dataclass(frozen=True)
class Mesh:
    points: np.ndarray
    cells: np.ndarray
    indices: np.ndarray  # logical node (i,j,k) -> point ID
    patches: dict  # patch name -> outward quads
    node_ids: np.ndarray = None  # compact to original, if a dry interior was removed
    cell_ids: np.ndarray = None

    @property
    def shape(self):
        return tuple(n - 1 for n in self.indices.shape)

    def surface(self, *names, **kwargs):
        return Interface(
            self.points, np.vstack([self.patches[n] for n in names or self.patches]), **kwargs
        )

    def nodes(self, *names):
        return np.unique(np.vstack([self.patches[n] for n in names or self.patches]))


def _counts(shape):
    if len(shape) != 3 or any(type(i) not in (int, np.int32, np.int64) or i < 1 for i in shape):
        raise ValueError("three positive integer cell counts required")
    return tuple(int(i) for i in shape)


def _positive(*lengths):
    if not np.isfinite(lengths).all() or min(lengths) <= 0:
        raise ValueError("positive finite dimensions required")


def _assemble(xyz, labels, wrap_j=False):
    if not np.isfinite(xyz).all():
        raise ValueError("invalid geometry")
    pts = xyz.reshape(-1, 3)
    ids = np.arange(len(pts)).reshape(xyz.shape[:3])
    if wrap_j:
        ids = np.concatenate((ids, ids[:, :1, :]), axis=1)
    c = np.stack(
        [
            ids[:-1, :-1, :-1],
            ids[1:, :-1, :-1],
            ids[1:, 1:, :-1],
            ids[:-1, 1:, :-1],
            ids[:-1, :-1, 1:],
            ids[1:, :-1, 1:],
            ids[1:, 1:, 1:],
            ids[:-1, 1:, 1:],
        ],
        axis=-1,
    )
    patches = {}
    for name, side in labels.items():
        boundary = np.take(c, 0 if side[1] == "-" else -1, axis="ijk".index(side[0]))
        patches[name] = boundary.reshape(-1, 8)[:, SIDES[side]]
    return Mesh(pts, c.reshape(-1, 8), ids, patches)


def block(size, shape, origin=(0.0, 0.0, 0.0)):
    """Cartesian block with patch names x-, x+, y-, y+, z-, z+."""
    _positive(*size)
    ni, nj, nk = _counts(shape)
    if len(origin) != 3 or len(size) != 3:
        raise ValueError("three dimensions required")
    xyz = np.stack(
        np.meshgrid(
            *(
                np.linspace(x, x + length, n + 1)
                for x, length, n in zip(origin, size, (ni, nj, nk))
            ),
            indexing="ij",
        ),
        axis=-1,
    )
    return _assemble(xyz, {a + s: b + s for a, b in zip("xyz", "ijk") for s in "-+"})


def tube(inner_radius, outer_radius, length, shape):
    """Thick-walled cylinder, polar mesh (radial, azimuthal, axial) along z."""
    nr, nt, nz = _counts(shape)
    _positive(inner_radius, outer_radius - inner_radius, length)
    if nt < 4:
        raise ValueError("tube requires at least four angular segments")
    r, theta, z = np.meshgrid(
        np.linspace(inner_radius, outer_radius, nr + 1),
        np.arange(nt) * (2 * np.pi / nt),
        np.linspace(0, length, nz + 1),
        indexing="ij",
    )
    xyz = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=-1)
    return _assemble(xyz, {"bore": "i-", "outer": "i+", "inlet": "k-", "outlet": "k+"}, wrap_j=True)


def naca0012(x):
    """NASA scaled sharp-edge NACA 0012 half-thickness as used by ASTRA.

    See https://tmbwg.github.io/turbmodels/naca0012_val.html
    """
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError("x/c must be in [0,1]")
    return 0.594689181 * (
        0.298222773 * np.sqrt(x)
        + x * (-0.127125232 + x * (-0.357907906 + x * (0.291984971 - 0.105174606 * x)))
    )


def chord_stations(count, *, trim=(0.0005, 0.003), cosine=1.0):
    """Non-dimensional stations shared by meshing and resolution checks."""
    if not (0 < trim[0] < 1 - trim[1] < 1 and 0 <= cosine <= 1):
        raise ValueError("invalid wing trimming or spacing")
    s = np.linspace(0.0, 1.0, count + 1)
    return trim[0] + (1 - sum(trim)) * ((1 - cosine) * s + cosine * 0.5 * (1 - np.cos(s * np.pi)))


def _section_scales(values, ns, thickness_ratio):
    """Canonical span-station multipliers shared by the case and mesh APIs."""
    if values is None:
        return None
    if (
        not isinstance(values, (list, tuple))
        or len(values) != ns + 1
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))
            for v in values
        )
    ):
        raise ValueError(f"section_thickness_scale needs {ns + 1} numbers from root to tip")
    try:
        scales = tuple(float(v) for v in values)
    except OverflowError as e:
        raise ValueError("section_thickness_scale needs finite numbers") from e
    if any(not 0 < float(thickness_ratio) * v < 1 for v in scales):
        raise ValueError("section_thickness_scale must give finite thickness ratios in (0, 1)")
    return scales


def wing(
    chord,
    span,
    alpha_deg,
    shape,
    *,
    trim=(0.0005, 0.003),
    cosine=1.0,
    thickness_ratio=0.12,
    axis_fraction=0.25,
    section_thickness_scale=None,
):
    """Finite symmetric wing. x downstream, y root to tip, z up.

    Scale the sharp-edged 0012 ordinates with thickness and optionally
    by one multiplier at each of the ns+1 span stations. Then rotate
    nose up about the specified axis. Trim tiny caps at both chord
    ends and close the exposed faces to avoid zero-volume hexes. Nominal
    chord and planform reference area use the untrimmed section.
    """
    nc, ns, nt = _counts(shape)
    _positive(chord, span)
    if not (0.0 < thickness_ratio < 1 and 0 <= axis_fraction <= 1):
        raise ValueError("invalid thickness or rotation axis")
    scales = _section_scales(section_thickness_scale, ns, thickness_ratio)
    x = chord_stations(nc, trim=trim, cosine=cosine)
    x, y, t = np.meshgrid(
        x, np.linspace(0, span, ns + 1), np.linspace(-1, 1, nt + 1), indexing="ij"
    )
    ratio = (
        thickness_ratio if scales is None else thickness_ratio * np.asarray(scales)[None, :, None]
    )
    h = naca0012(x) * t * (ratio / 0.12)
    a = np.deg2rad(alpha_deg)
    X = chord * (axis_fraction + (x - axis_fraction) * np.cos(a) + h * np.sin(a))
    Z = chord * (h * np.cos(a) - (x - axis_fraction) * np.sin(a))
    if scales is not None and np.any(
        np.diff(X, axis=2) * np.sin(a) + np.diff(Z, axis=2) * np.cos(a) <= 0
    ):
        raise ValueError("section_thickness_scale collapses a layer at this precision")
    return _assemble(
        np.stack([X, y, Z], axis=-1),
        {"nose": "i-", "trailing": "i+", "root": "j-", "tip": "j+", "lower": "k-", "upper": "k+"},
    )


def boundary_faces(cells):
    """Exterior of an arbitrary subset of consistently ordered hexes."""
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != 8:
        raise ValueError("expected (n,8) cells")
    faces = cells[:, list(SIDES.values())].reshape(-1, 4)
    _, indices, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("non-manifold volume junction")
    return faces[indices[counts == 1]]


def skin(shape):
    """Return a mask selecting the outermost layer of a logical block."""
    return np.any(
        [(x == 0) | (x == n - 1) for x, n in zip(np.indices(shape), shape)], axis=0
    ).ravel()


def compact_mesh(mesh, nodes, cells):
    """Compact a conforming mesh while retaining every original wetted patch.

    Logical indices equal -1 at removed interior nodes and must only be used
    on preserved parts of the mesh. Input cell and node IDs are original IDs.
    """
    for v, n in ((nodes, len(mesh.points)), (cells, len(mesh.cells))):
        if (
            v.ndim != 1
            or not len(v)
            or v.dtype.kind not in "iu"
            or v.min() < 0
            or v.max() >= n
            or not np.array_equal(np.unique(v), v)
        ):
            raise ValueError("invalid original node/cell references")
    if not np.array_equal(nodes, np.unique(mesh.cells[cells])):
        raise ValueError("design node references disagree with retained cells")
    ids = np.full(len(mesh.points), -1, dtype=int)
    ids[nodes] = np.arange(len(nodes))
    patches = {k: ids[v] for k, v in mesh.patches.items()}
    if any((v < 0).any() for v in patches.values()):
        raise ValueError("a wetted surface node was removed")
    return Mesh(
        mesh.points[nodes], ids[mesh.cells[cells]], ids[mesh.indices], patches, nodes, cells
    )
