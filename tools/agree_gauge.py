"""Audit the rigid-frame equilibrium term of the sharp link reaction.

This independent sectional sum evaluates the change of torque from changing
the background velocity in ASTRA H. It does not alter the flow or forces.
Requires paired intersections and all intercepted links present.
"""

from __future__ import annotations

import numpy as np

from tools import agree_data as ag
from tools import agree_orbit as driver

AXES = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])
BETA = np.array([2 / 3, 2 / 3, 1 / 6, 1 / 6])
MULTIPLICITY = np.array([3, 3, 1, 1])


def widths(xz, origin, h):
    """Signed line integrals in lattice units over four projected directions."""
    polygon = (xz - np.asarray(origin)[::2]) / h + np.array([2.179e-10, 4.713e-10])
    # For d=(dx,dz), an intersecting lattice line has integer dx*z-dz*x.
    normal = polygon @ (AXES[:, ::-1] * [-1, 1]).T
    delta = np.roll(normal, -1, axis=0) - normal
    order = np.ceil(normal).astype(int)
    after = np.roll(order, -1, axis=0)
    first = np.minimum(order, after)
    count = np.abs(after - order)
    edge, column = np.unravel_index(np.repeat(np.arange(count.size), count.ravel()), count.shape)
    line = (
        first[edge, column]
        + np.arange(len(edge))
        - (np.cumsum(count).reshape(count.shape) - count)[edge, column]
    )
    step = delta[edge, column]
    t = (line - normal[edge, column]) / step
    # Parametrize each line by x except the vertical family (use z).
    axis = (column == 1).astype(int)
    at = polygon[edge, axis]
    end = polygon[(edge + 1) % len(polygon), axis]
    crossing = at + (end - at) * t
    measure = np.bincount(column, weights=np.sign(step) * crossing, minlength=4)
    if np.any(measure <= 0) or np.any(np.bincount(column, weights=np.sign(step), minlength=4)):
        raise ValueError("unpaired cut section")
    return measure, int(count.sum(axis=0) @ MULTIPLICITY)


def gauge_moment(measure, frame):
    """Moment added by subtracting uniform equilibrium, in lattice units."""
    ux, uz = frame
    a, b = ux * uz**2, uz * ux**2
    cubic = np.array([-0.5 * a, -0.5 * b, 0.25 * (a + b), 0.25 * (a - b)])
    odd = -BETA * (AXES @ frame) - 2 * cubic
    # The d-parallel part vanishes within each chord. A common chord
    # measure across all d would also give zero net moment by isotropy.
    return measure @ (odd * (AXES[:, 1] * ux - AXES[:, 0] * uz))


def body_frame(xz, velocity):
    """Area mean on an extruded section reduces to length-weighted midpoint."""
    lengths = np.linalg.norm(np.roll(xz, -1, axis=0) - xz, axis=1)
    return np.average((velocity + np.roll(velocity, -1, axis=0)) / 2, axis=0, weights=lengths)


def shift(c, p, v, origin, links):
    """Single-body minus mirror-assembly moment (N m) on one span plane."""
    width, expected = widths(p, origin, c.h)
    if expected != links:
        raise ValueError("incomplete projected set of cut links")
    one = body_frame(p, v) * c.dt / c.h
    pair = one * [1, 0]
    return ag.RHO * c.h**5 / c.dt**2 * (gauge_moment(width, one) - gauge_moment(width, pair))


def cycle(c, ref, angle, rate, links):
    """Difference per cycle from the frame choice at fixed kinematics only."""
    if any(a.shape != (c.period,) for a in (angle, rate, links)):
        raise ValueError("one full period is required")
    mesh = ag.CHORD * (ref.vertices - ag.EA)
    origin = c.options()["origin"]
    moment = np.empty(c.period)
    for j, (a, w, k) in enumerate(zip(angle, rate, links)):
        xz = driver.rotate(mesh, a)
        velocity = xz[:, ::-1] * [w, -w]
        moment[j] = shift(c, xz, velocity, origin, k)
    coeff = moment / (c.q * ag.CHORD**2 * c.h)
    return dict(
        peak_abs_dCM=np.abs(coeff).max(),
        rms_dCM=np.sqrt(np.mean(coeff**2)),
        delta_work_J=ag.TORQUE * ag.closed_work(angle, coeff),
        endpoint_delta_work_J=(moment @ rate) * c.dt * ag.SPAN / c.h,
    )
