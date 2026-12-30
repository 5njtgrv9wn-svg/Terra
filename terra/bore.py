"""Conforming acoustic mesh of a circular pipe, including the central core."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tube import _boundary


@dataclass(frozen=True)
class BoreMesh:
    points: np.ndarray
    cells: np.ndarray
    stations: np.ndarray  # node IDs, rows are cross sections
    ring: np.ndarray  # wall node IDs, columns are axial stations
    average: np.ndarray  # consistent nodal pressure weights for one cross section
    quads: np.ndarray  # plane connectivity, relative to one station
    min_edge: float

    def sample(self, pressure):
        """Middle section mean, +x minus −x and +y minus −y wall pressures."""
        j = len(self.stations) // 2
        w = pressure[self.ring[:: len(self.ring) // 4, j]]
        return self.average @ pressure[self.stations[j]], w[0] - w[2], w[1] - w[3]


def dimensions(nt, nz, radial_layers=None):
    """Counts of annular bands, liquid nodes and Hex8 cells."""
    if type(nt) is not int or nt < 8 or nt % 8 or type(nz) is not int or nz < 2:
        raise ValueError("3-D bore needs a multiple of eight sectors and two axial intervals")
    nr = nt // 8 if radial_layers is None else radial_layers
    if type(nr) is not int or nr < 1:
        raise ValueError("radial_layers must be a positive integer")
    n = nt // 4
    return nr, ((n + 1) ** 2 + nr * nt) * (nz + 1), (n * n + nr * nt) * nz


def fill_bore(mesh, radial_layers=None):
    """Reuse the actual polygon at the wall. The axis has no collapsed cells."""
    _, nt, nz = mesh.shape
    nr, _, _ = dimensions(nt, nz, radial_layers)
    n = nt // 4
    boundary = mesh.points[mesh.indices[0, :-1, 0], :2]
    z = mesh.points[mesh.indices[0, 0], 2]
    half = 0.5 * np.linalg.norm(boundary[0])
    stations = np.linspace(-half, half, n + 1)
    core = np.stack(np.meshgrid(stations, stations, indexing="ij"), axis=-1).reshape(-1, 2)
    a = np.arange(len(core)).reshape(n + 1, n + 1)
    quads = [np.stack((a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]), axis=-1).reshape(-1, 4)]
    # Start at +x halfway up the east edge, following the shell azimuths.
    perimeter = np.roll(np.r_[a[-1, :-1], a[:0:-1, -1], a[0, :0:-1], a[:-1, 0]], -n // 2)
    start = core[perimeter]
    rings = [core]
    for i in range(1, nr + 1):
        r = i / nr
        rings.append((1 - r) * start + r * boundary)
        nxt = len(core) + (i - 1) * nt + np.arange(nt)
        quads.append(np.stack((perimeter, nxt, np.roll(nxt, -1), np.roll(perimeter, -1)), axis=1))
        perimeter = nxt
    xy = np.concatenate(rings)
    quad = np.concatenate(quads)
    ids = np.arange((nz + 1) * len(xy)).reshape(nz + 1, len(xy))
    points = np.column_stack((np.tile(xy, (nz + 1, 1)), np.repeat(z, len(xy))))
    cells = np.concatenate((ids[:-1, quad], ids[1:, quad]), axis=2).reshape(-1, 8)
    # Integrate the Q1 interpolant over the physical, possibly non-affine,
    # plane quads. A simple average would over-weight the corners of the core.
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    weight = np.zeros(len(xy))
    coords = xy[quad]
    for xi, eta in signs / np.sqrt(3):
        sx, sy = signs.T
        shape = (1 + sx * xi) * (1 + sy * eta) / 4
        derivative = np.stack((sx * (1 + sy * eta), sy * (1 + sx * xi))) / 4
        jac = derivative @ coords
        det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
        if not np.all(det > 0):
            raise ValueError("invalid fluid element at pipe core transition")
        np.add.at(weight, quad, det[:, None] * shape)
    edges = np.linalg.norm(coords - np.roll(coords, -1, axis=1), axis=2)
    return BoreMesh(
        points,
        cells,
        ids,
        ids[:, perimeter].T,
        weight / weight.sum(),
        quad,
        float(min(np.diff(z).min(), edges.min())),
    )


def build_cavity(
    mesh, dt, *, rho_kg_m3, sound_speed_m_s, inlet, outlet, initial_Pa=0.0, radial_layers=None
):
    """Small-disturbance liquid with pressure specified independently at either end."""
    from .cavity import Cavity, wet_surface

    grid = fill_bore(mesh, radial_layers)
    surface = wet_surface(mesh.points, mesh.patches["bore"])
    fluid = Cavity(
        grid.points,
        grid.cells,
        surface,
        dt=dt,
        rho=rho_kg_m3,
        speed=sound_speed_m_s,
        p0=initial_Pa,
        pressure_bc=[(grid.stations[0], _boundary(inlet)), (grid.stations[-1], _boundary(outlet))],
    )
    fluid.grid = grid
    return fluid
