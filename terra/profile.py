"""Fit an untrimmed NACA fluid surface independently of the structural mesh."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .interface import Wall, vectors
from .mesh import chord_stations, naca0012
from .sharp import Skin


def _surface_indices(m, ns, nt, capped):
    """Weld the nose and trailing edge, including the caps at each free tip."""
    nodes = np.full((m + 1, ns + 1, nt + 1), -1, dtype=int)
    nodes[:, :, [0, -1]] = 0
    if capped:
        nodes[:, [0, -1], :] = 0
    nodes[[0, -1], :, 1:] = -1
    ijk = np.nonzero(nodes == 0)
    nodes[ijk] = np.arange(len(ijk[0]))
    nodes[[0, -1], :, 1:] = nodes[[0, -1], :, :1]

    def faces(a, reverse):
        q = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], axis=-1)
        t = q[..., [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        t = t[np.all(t != np.roll(t, 1, axis=1), axis=1)]
        return t[:, ::-1] if reverse else t

    parts = [faces(nodes[:, :, -1], False), faces(nodes[:, :, 0], True)]
    if capped:
        parts += [faces(nodes[:, 0, :], False), faces(nodes[:, -1, :], True)]
    return ijk, np.vstack(parts)


def _map(mesh, c, indices):
    """Reproduce affine fields even across the trimmed ends.

    Start from a chord interpolation along the same thickness coordinate.
    Close the ordinate gap to the exact section with the smallest equal and
    opposite changes of the upper/lower weights on the two local stations.
    All points in a row have span index j, so the local thickness ratio
    (including any section multiplier) cancels out of these weights.
    No division by the extrapolated height near the trailing edge is needed.
    """
    nc, _, nt = mesh.shape
    i, j, k = indices
    x = 0.5 * (1 - np.cos(np.pi * i / c.skin_panels))
    end = (i == 0) | (i == c.skin_panels)
    eta = np.where(end, 0.0, 2 * k / nt - 1)
    target = eta * naca0012(x)
    base = chord_stations(nc, cosine=c.cosine)
    left = np.clip(np.searchsorted(base, x) - 1, 0, nc - 1)
    right = left + 1
    w = (x - base[left]) / (base[right] - base[left])
    h0, h1 = naca0012(base[left]), naca0012(base[right])
    error = target - eta * ((1 - w) * h0 + w * h1)
    corr = 0.5 * error / (h0**2 + h1**2)
    # At the ends, collapse to the mid-chord-plane ordinate. Only surface
    # nodes are used. This also works on a solid with a removed core.
    rows = np.arange(len(i))
    weights, columns = [], []
    for idx, weight, height in [(left, 1 - w, h0), (right, w, h1)]:
        s = height * corr
        b = np.where(end, 0.5 * weight, 0.0)
        weights.extend([np.where(end, 0.0, weight), b - s, b + s])
        columns.extend([mesh.indices[idx, j, k], mesh.indices[idx, j, 0], mesh.indices[idx, j, -1]])
    cols = np.concatenate(columns)
    if np.any(cols < 0):
        raise ValueError("airfoil mapping requires an intact outer skin")
    H = csr_matrix(
        (np.concatenate(weights), (np.tile(rows, len(columns)), cols)),
        shape=(len(rows), len(mesh.points)),
    )
    H.eliminate_zeros()
    return H


class ProfileSkin(Skin):
    """Untrimmed conforming fluid triangles with work-conjugate nodal reactions."""

    def __init__(self, mesh, c):
        self.points = mesh.points
        self.faces = np.vstack(list(mesh.patches.values()))  # structural quads for export
        capped = "root" in mesh.patches
        if capped != ("tip" in mesh.patches):
            raise ValueError("expected two caps or a periodic extrusion")
        _, ns, nt = mesh.shape
        indices, self.triangles = _surface_indices(c.skin_panels, ns, nt, capped)
        i, j, k = indices
        # Welded ends have zero separation by construction. Pair the remaining
        # lower and upper profile vertices at equal chord and span stations.
        interior = (i > 0) & (i < c.skin_panels)
        self.profile_pairs = (
            np.flatnonzero(interior & (k == 0)),
            np.flatnonzero(interior & (k == nt)),
        )
        self.H = _map(mesh, c, indices)
        self.count = self.H.shape[0]
        self.reference = self.H @ self.points
        self.area, self.normal = self._geometry(self.reference)

    def wall(self, u, v):
        x = self.reference + self.H @ vectors(u, len(self.points), "displacement")
        v = self.H @ vectors(v, len(self.points), "velocity")
        area, normal = self._geometry(x)
        return Wall(x, v, area, normal)

    def distribute(self, forces):
        return self.H.T @ vectors(forces, self.count, "vertex reactions")


def sharp_skin(mesh, c):
    return ProfileSkin(mesh, c) if c.skin_panels else Skin(mesh)


def wall_archive(surface):
    """Sufficient to replay the aerodynamic geometry from stored solid motion."""
    surface = getattr(surface, "surface", surface)
    if not isinstance(surface, ProfileSkin):
        return {}
    return dict(
        wall_points=surface.reference,
        wall_triangles=surface.triangles,
        wall_map_data=surface.H.data,
        wall_map_indices=surface.H.indices,
        wall_map_indptr=surface.H.indptr,
    )
