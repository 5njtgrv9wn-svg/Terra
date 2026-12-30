"""Independent small-motion potential-flow estimate of submerged plate modes.

No coefficient from this calculation enters the viscous ASTRA run.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, solve

from .plunge_plate import _grid


def influence(nx, ny, dx, dy, mirror=0):
    """Normal velocity per unit potential jump at rectangular panel centers.

    A constant jump has a unit vortex ring around its boundary. Integrating
    Biot–Savart on the four straight edges gives the four signed corner terms.
    mirror=+1 puts an impermeable reflection plane immediately above the root.
    mirror=-1 uses a zero-potential image there. The tip is always free.
    """
    if (
        type(nx) is not int
        or type(ny) is not int
        or min(nx, ny) < 1
        or not 0 < dx < np.inf
        or not 0 < dy < np.inf
        or mirror not in (-1, 0, 1)
    ):
        raise ValueError("invalid panel grid or root image")
    a = np.arange(nx)[:, None]
    b = np.arange(ny * (1 + abs(mirror)))[None, :]
    table = 0
    for x in ((0.5 - a) * dx, (0.5 + a) * dx):
        for y in ((0.5 - b) * dy, (0.5 + b) * dy):
            table = table + np.hypot(x, y) / (x * y)
    table /= 4 * np.pi
    i, j = _grid(np.arange(nx), np.arange(ny))

    def assemble(start, end):
        di = np.abs(i[start:end, None] - i)
        rows = table[di, np.abs(j[start:end, None] - j)]
        if mirror:
            rows += mirror * table[di, j[start:end, None] + j + 1]
        return rows

    # Bound temporary integer arrays while filling a dense direct solve.
    out = np.empty((nx * ny, nx * ny), order="F")
    for start in range(0, nx * ny, 64):
        out[start : start + 64] = assemble(start, start + 64)
    return out


def added_mass(plate, nx=16, *, modes=8, mirror=0):
    """Generalized added mass including the cross terms with imposed plunge."""
    if type(modes) is not int or not 1 <= modes <= plate.size or type(nx) is not int or nx < 2:
        raise ValueError("invalid panel or mode count")
    p = plate.p
    ny = max(1, round(nx * p.span_m / p.chord_m))
    dx, dy = p.chord_m / nx, p.span_m / ny
    x, y = _grid((np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy)
    phi = plate.shapes(x, y, modes)
    motion = np.column_stack((np.full(len(x), p.normal[2]), phi))
    jump = solve(influence(nx, ny, dx, dy, mirror), motion, assume_a="pos", overwrite_a=True)
    model = plate.rho * dx * dy * (motion.T @ jump)
    return 0.5 * (model + model.T)


def estimate_water(plate, speed, nx=16, *, modes=8, mirror=0):
    """First submerged frequencies and a driven inertial response at Sr_c=.3."""
    p = plate.p
    A = added_mass(plate, nx, modes=modes, mirror=mirror)
    K = np.diag(plate.omega2[:modes])
    M = np.eye(modes) + A[1:, 1:]
    w2, Q = eigh(K, M)
    hz = np.sqrt(w2) / (2 * np.pi)
    added = float(Q[:, 0] @ A[1:, 1:] @ Q[:, 0] / (Q[:, 0] @ Q[:, 0]))
    # This still-water transfer excludes through-flow, viscosity and circulation.
    w = 2 * np.pi * 0.3 * speed / p.chord_m
    b = plate.base_mass @ plate.vectors[:, :modes] + A[0, 1:]
    tip = plate.shapes([p.chord_m / 2], [p.span_m], modes)[0]
    response = 1 + p.normal[2] * tip @ np.linalg.solve(K - w * w * M, w * w * b)
    return dict(
        panels_chord=nx,
        panels_span=max(1, round(nx * p.span_m / p.chord_m)),
        root_image=mirror,
        modes=modes,
        water_Hz=hz[:3],
        water_Sr=hz[:3] * p.chord_m / speed,
        dry_first_Hz=plate.Hz[0],
        first_added_over_solid=added,
        plunge_added_kg=A[0, 0],
        inertial_transfer_0_3=response,
    )
