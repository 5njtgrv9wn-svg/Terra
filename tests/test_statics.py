"""Independent nodal force and moment checks on non-affine patch faces."""

import numpy as np
import pytest

from terra.mesh import wing
from terra.statics import _patch_loads


@pytest.mark.parametrize("integrated", [False, True])
def test_tapered_wing_tip_uses_consistent_traction_loads(integrated):
    mesh = wing(0.08, 0.16, 5, (3, 6, 4))
    weights = np.zeros(len(mesh.points))
    # Each planar tip trapezoid has height h(x) interpolated linearly
    # between its two parallel sides. Integrate the x shape functions
    # against h(x), then split each side equally between top and bottom.
    for face in mesh.patches["tip"]:
        a, b, c, d = mesh.points[face]
        # Cross products include the in-plane rotation of the airfoil.
        left = np.linalg.norm(np.cross(b - a, d - a))
        right = np.linalg.norm(np.cross(c - d, d - a))
        weights[face[:2]] += (2 * left + right) / 12
        weights[face[2:]] += (left + 2 * right) / 12
    assert weights.sum() > 0
    traction = np.array([120.0, -1000.0, -40.0])
    if integrated:
        load = dict(force_N=traction * weights.sum())
    else:
        load = dict(pressure_Pa=1000, shear_Pa=[120, 0, -40])
    force = _patch_loads(mesh, [dict(patch="tip", **load)])
    np.testing.assert_allclose(force, weights[:, None] * traction, atol=1e-16)
    centroid = weights @ mesh.points / weights.sum()
    moment = np.cross(mesh.points - centroid, force).sum(axis=0)
    np.testing.assert_allclose(moment, 0.0, atol=1e-16)
