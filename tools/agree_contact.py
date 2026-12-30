"""Independent section contact geometry and pressure diagnostics for AGREE.

In the span-one D3Q19 projection the two x-y diagonals and the cardinal
x population see the same projected x-link. The sum of 6*w is 2/3 for
each in-plane cardinal direction, 1/6 for each in-plane diagonal.
Multiplying by gauge pressure retains the isotropic, zero-speed equilibrium
term only. This does not separate the physical viscous stress from the
numerical error of an interpolated moving boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tools import agree_data as ag
from tools import agree_orbit as driver

AXES = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=int)
MULTIPLICITY = np.array([3, 3, 1, 1])
BETA = np.array([2 / 3, 2 / 3, 1 / 6, 1 / 6])
# ASTRA skin.h first tie breaker in the projected plane. Fail a mismatch
# in native cut counts rather than silently changing the sampled sites.
TIE = np.array([2.179e-10, 4.713e-10])
NEIGHBORS = np.vstack((AXES, -AXES))


@dataclass(frozen=True)
class Contacts:
    sites: np.ndarray
    coeff: np.ndarray
    directed: np.ndarray

    @property
    def native_links(self):
        return int(self.directed @ MULTIPLICITY)

    def require_counts(self, diag, bodies):
        if diag["sites"] != bodies * len(self.sites) or diag["links"] != bodies * self.native_links:
            raise ValueError(
                f"cut mismatch at step {diag['step']}, "
                f"expected {bodies * len(self.sites)} sites, {bodies * self.native_links} links, "
                f"got {diag['sites']} and {diag['links']}"
            )


def _crossings(polygon, direction):
    """Intersect each edge with the integer lines normal to (-dz,dx)."""
    dx, dz = direction
    projection = polygon[:, 1] * dx - polygon[:, 0] * dz
    other = np.roll(projection, -1)
    low = np.ceil(np.minimum(projection, other)).astype(int)
    count = np.ceil(np.maximum(projection, other)).astype(int) - low
    edge = np.repeat(np.arange(len(polygon)), count)
    line = low[edge] + np.arange(len(edge)) - (np.cumsum(count) - count)[edge]
    diff = (other - projection)[edge]
    along = 0 if dx else 1
    axis = polygon[:, along]
    s = axis[edge] + (line - projection[edge]) / diff * (np.roll(axis, -1) - axis)[edge]
    # Outward normal of this CCW segment dotted with d has sign(diff).
    entering = diff < 0
    i = np.floor(s).astype(int) + ~entering
    x, z = (i, line + dz * i) if dx else (-line, i)
    return np.column_stack((x, z, np.where(entering, 1, -1)))


def contact_rule(xz, h, origin, mask):
    """Return primary-profile exterior contact sites and lift/drag/moment map.

    Work per unit span in SI. The moment origin is the elastic axis (0,0).
    Moving the arm from the link foot back to its lattice site changes no
    moment because the pressure contribution is parallel to the link.
    """
    if mask.ndim != 3 or mask.shape[1] != 1:
        raise ValueError("contacts require a span-one lattice")
    offset = np.asarray(origin)[[0, 2]]
    poly = (np.asarray(xz) - offset) / h + TIE
    if (
        poly.min() < 4
        or np.any(poly.max(axis=0) > np.array(mask.shape)[[0, 2]] - 5)
        or not np.isfinite(poly).all()
    ):
        raise ValueError("contact geometry outside the sampling halo")
    points, weights, counts = [], [], []
    for direction, multiplier in zip(AXES, BETA):
        crossings = np.unique(_crossings(poly, direction), axis=0)
        fluid = ~mask[crossings[:, 0], 0, crossings[:, 1]]
        rows = crossings[fluid]
        points.append(rows[:, :2])
        weights.append(h * multiplier * rows[:, 2, None] * direction)
        counts.append(len(rows))
    sites, inverse = np.unique(np.vstack(points), axis=0, return_inverse=True)
    force = np.zeros((len(sites), 2))
    np.add.at(force, inverse.ravel(), np.vstack(weights))
    x, z = (offset + h * sites).T
    drag, lift = force.T
    coeff = np.column_stack((lift, drag, z * drag - x * lift))
    if not len(sites) or np.max(np.abs(coeff.sum(axis=0))) > 1e-12:
        raise ValueError("open pressure quadrature or inconsistent mask")
    ijk = np.column_stack((sites[:, 0], np.zeros(len(sites), int), sites[:, 1]))
    return Contacts(ijk, coeff, np.asarray(counts))


def layers(contact, mask):
    """Contact sites and the next two disjoint fluid rings in eight-connectivity."""
    nz = mask.shape[2]
    steps = NEIGHBORS[:, 0] * nz + NEIGHBORS[:, 1]
    current = contact.sites[:, 0] * nz + contact.sites[:, 2]
    groups = [current]
    for _ in range(2):
        possible = np.unique((current[:, None] + steps).ravel())
        candidates = possible[~mask.ravel()[possible]]
        current = np.setdiff1d(candidates, np.concatenate(groups), assume_unique=True)
        if not len(current):
            raise ValueError("missing exterior fluid ring")
        groups.append(current)
    ids = np.concatenate(groups)
    ijk = np.column_stack((ids // nz, np.zeros(len(ids), int), ids % nz))
    return ijk, np.cumsum([len(s) for s in groups])[:-1]


def contact_loads(c, angle, contact, pressure):
    lift, drag, moment = pressure @ contact.coeff
    cl, cd, cm = np.array((lift, drag, moment)) / (c.q * ag.CHORD * np.array([1, 1, ag.CHORD]))
    qx, qz = driver.quarter(angle) / ag.CHORD
    return np.array([cl, cd, cm + qx * cl - qz * cd])


def pressure_layers(c, rule, values):
    """Direct quadrature at the two probe offsets, then their wall extrapolation."""
    _, maps = rule
    near, far = np.einsum("jiq,i->jq", maps, values) / (c.q * ag.CHORD * np.array([1, 1, ag.CHORD]))
    return near, far, 2.5 * near - 1.5 * far


def pressure_counts(contact, rule, nz):
    """Count unique contributing sites per projection and their overlaps."""
    sites, maps = rule
    idx = sites[:, 0] * nz + sites[:, 2]
    primary = contact.sites[:, 0] * nz + contact.sites[:, 2]
    near, far = (idx[np.any(a != 0, axis=1)] for a in maps)
    return np.array(
        [
            len(primary),
            contact.native_links,
            len(near),
            len(far),
            len(np.intersect1d(primary, near)),
            len(np.intersect1d(primary, far)),
            len(np.intersect1d(near, far)),
            len(np.unique(np.r_[primary, near, far])),
        ],
        dtype=int,
    )


COUNT_COLUMNS = (
    "contact",
    "directed_links",
    "near",
    "far",
    "contact_near",
    "contact_far",
    "near_far",
    "union",
)
