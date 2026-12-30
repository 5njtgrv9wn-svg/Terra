"""A separate periodic incompressible impulse calculation on the plunge markers.

A Fourier pressure projection measures sensitivity of the apparent water
mass to the regularized velocity constraint. No ASTRA step or time fit
enters this diagnostic. It models neither a viscous transient nor an outlet.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.fft import fftfreq, irfftn, rfftfreq
from scipy.linalg import eigh
from scipy.sparse import csr_matrix

from terra.output import save_json
from terra.plunge import Plunge
from terra.plunge_image import REFLECTION, root_index
from tools.plunge_dry import holder_case


def roma(positions, origin, dx, shape):
    """Three-point Roma interpolation, with columns restricted to touched sites."""
    x = (positions - origin) / dx
    i = np.floor(x + 0.5).astype(int)
    d = x - i
    w = (1 + np.sqrt(1 - 3 * d * d)) / 3
    table = np.stack(((1 - w - d) / 2, w, (1 - w + d) / 2), axis=1)
    ix = np.indices((3, 3, 3)).reshape(3, -1).T
    locations = (i[:, None, :] + ix[None, :, :] - 1) % np.asarray(shape)
    weights = np.prod(table[:, ix, np.arange(3)], axis=-1)
    nodes, inverse = np.unique(locations.reshape(-1, 3), axis=0, return_inverse=True)
    op = csr_matrix(
        (weights.ravel(), inverse.ravel(), 27 * np.arange(len(i) + 1)), shape=(len(i), len(nodes))
    )
    return nodes, op


def symbol(shape, i, j):
    """Orthogonal solenoidal projector for real periodic spectral derivatives."""
    axes = [fftfreq(shape[0]), fftfreq(shape[1]), rfftfreq(shape[2])]
    for a, n in zip(axes, shape):
        if n % 2 == 0:
            a[n // 2] = 0.0
    k = np.meshgrid(*axes, indexing="ij", sparse=True)
    squared = sum(b**2 for b in k)
    squared[squared == 0] = 1
    return float(i == j) - (k[i] * k[j]) / squared


def mobility(nodes, J, shape, *, image_index=None):
    """Assemble J P Jᵀ, optionally adding the symmetric source across the root."""
    n = J.shape[0]
    B = np.empty((3, n, 3, n))
    for i in range(3):
        for j in range(i + 1):
            g = irfftn(symbol(shape, i, j), s=shape, workers=1)
            # J is sparse, and the impulse response only depends on the
            # difference of grid locations. Keep temporary arrays local.
            R = np.empty((len(nodes), n))
            for start in range(0, len(nodes), 96):
                batch = slice(start, start + 96)
                a, b, c = ((nodes[batch, k, None] - nodes[:, k]) for k in range(3))
                kernel = g[a, b, c]
                if image_index is not None:
                    # An exactly aligned reflection permutes the interpolation
                    # sites of the second half. Only its y impulse changes sign.
                    mirror = (nodes[batch, 1, None] + nodes[:, 1] - image_index) % shape[1]
                    kernel += REFLECTION[j] * g[a, mirror, c]
                R[batch] = (J @ kernel.T).T
            B[i, :, j] = J @ R
            B[j, :, i] = B[i, :, j].T
    return B


def response(c, d, mobility, velocity, rtol=1.0e-11):
    """Minimum-norm jump for the specified velocity. Report any lost constraints."""
    val, vec = eigh(mobility)
    if val[0] < -1.0e-10 * val[-1]:
        raise ValueError("indefinite impulse mobility")
    keep = val > rtol * val[-1]
    coeff = vec[:, keep].T @ velocity
    projected = vec[:, keep] @ coeff
    residual = np.linalg.norm(projected - velocity, axis=0) / np.linalg.norm(velocity, axis=0)
    mass = c.rho_kg_m3 * c.dx**3 * (coeff.T @ (coeff / val[keep, None]))
    w2, V = eigh(np.diag(d.k), np.eye(d.count) + mass)
    v = V[:, 0]
    return dict(
        rank=int(keep.sum()),
        constraints=len(val),
        cutoff=rtol,
        relative_velocity_defect=float(max(residual)),
        condition_resolved=val[-1] / val[keep][0],
        first_added_over_solid=v @ mass @ v / (v @ v),
        Hz=np.sqrt(w2[:3]) / (2 * np.pi),
        Sr_c=np.sqrt(w2[0]) * c.transit_s / (2 * np.pi),
    )


def estimate(c):
    if c.rigid:
        raise ValueError("need a flexible specimen")
    d = c.dynamics()
    meta = c.flow_options
    nodes, J = roma(d.surface.reference, meta["origin"], meta["dx"], meta["shape"])
    M = mobility(nodes, J, meta["shape"], image_index=root_index(c) if c.root_image else None)
    n = J.shape[0]
    normal = np.einsum("i,imjn,j->mn", d.normal, M, d.normal)
    phi = d.surface.H @ d.phi
    v = (d.normal[:, None, None] * phi[None, :, :]).reshape(3 * n, d.count)
    return dict(
        cells_per_chord=c.cells_per_chord,
        grip_m=c.plate.grip_m,
        root_image=c.root_image,
        reference_speed_m_s=c.reference_speed_m_s,
        shape=meta["shape"],
        wall_cells=c.wall_cells,
        offset_dx=c.offset_dx,
        interacting_sites=len(nodes),
        normal=response(c, d, normal, phi),
        no_slip=response(c, d, M.reshape(3 * n, 3 * n), v),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    cases = []
    for n, wall, offset in [
        (12, (12, 18), 0.0),
        (12, (16, 24), 0.0),
        (16, (16, 24), 0.0),
        (16, (16, 24), 0.5),
    ]:
        row = estimate(Plunge(cells_per_chord=n, wall_cells=wall, offset_dx=offset))
        cases.append(row)
        print(n, wall, offset, row["normal"]["Sr_c"], row["no_slip"]["Sr_c"])
    holder = estimate(holder_case())
    cases.append(holder)
    print("6 mm holder", holder["normal"]["Sr_c"], holder["no_slip"]["Sr_c"])
    mirrored = estimate(replace(holder_case(), root_image=True))
    cases.append(mirrored)
    print("6 mm holder and root image", mirrored["normal"]["Sr_c"], mirrored["no_slip"]["Sr_c"])
    save_json(args.out, cases)


if __name__ == "__main__":
    main()
