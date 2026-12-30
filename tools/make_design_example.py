"""Write a curved, tapered support with a through-hole and two load cases."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from terra.mesh import block


def example():
    shape = (18, 3, 6)
    mesh = block((0.36, 0.06, 0.12), shape)
    i, _, k = np.indices(shape)
    opening = (i >= 7) & (i < 11) & (k >= 2) & (k < 4)
    nodes, indices = np.unique(mesh.cells[~opening.ravel()], return_inverse=True)
    points = mesh.points[nodes]
    x, y, z = points.T
    # Use the original coordinates to identify supports and loaded pads.
    fixed = np.isclose(x, 0.0) | np.isclose(x, 0.36)
    forces = np.zeros((2, len(nodes), 3))
    for f, station, load in zip(forces, [0.12, 0.24], [[0, 0, -1000], [0, 150, -750]]):
        pad = np.isclose(x, station) & np.isclose(z, 0.12)
        f[pad] = np.asarray(load) / pad.sum()
    rise = 4.0 * (x / 0.36) * (1.0 - x / 0.36)
    z += 0.06 * rise
    y[:] = (y - 0.03) * (1.0 - 0.25 * rise)
    # Keep both jambs of the opening, even though they carry no applied force.
    jambs = ((i == 6) | (i == 11)) & (k >= 2) & (k < 4)
    return dict(
        points=points,
        cells=indices.reshape(-1, 8),
        fixed=fixed,
        force_N=forces,
        protected=jambs[~opening],
        material_ids=np.full(len(indices.reshape(-1, 8)), "al-6061-t6"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .npz file")
    destination = parser.parse_args().output
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as file:
        np.savez_compressed(file, **example())
    print(destination)


if __name__ == "__main__":
    main()
