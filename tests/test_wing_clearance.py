"""Verify retained webs, rejected panel closure and rigid translation invariance."""

import numpy as np
import pytest

from terra.mesh import compact_mesh, skin, wing
from terra.profile import ProfileSkin
from terra.wing import WingCase
from terra.wing_clearance import WingClearance, retained

SHAPE = (8, 7, 6)


def hollow():
    full = wing(0.08, 0.16, 13.0, SHAPE)
    cells = np.flatnonzero(skin(SHAPE))
    nodes = np.unique(full.cells[cells])
    return compact_mesh(full, nodes, cells)


def test_protected_ribs_and_spars():
    i, j, k = np.indices(SHAPE)
    assert np.array_equal(retained(SHAPE), skin(SHAPE))
    zone = retained(SHAPE, [1, 6], [3]).reshape(SHAPE)
    expected = (i == 1) | (i == 6) | (j == 3) | skin(SHAPE).reshape(SHAPE)
    assert np.array_equal(zone, expected)
    for bad in ([True], [1.0], [-1], [7], [0, 0], None, 2):
        with pytest.raises(ValueError, match="ribs"):
            retained(SHAPE, ribs=bad)
    with pytest.raises(ValueError, match="spars"):
        retained(SHAPE, spars=[8])


def test_inner_skin_crossing_even_with_clear_external_boundary():
    m = hollow()
    guard = WingClearance(m)
    assert len(guard.lo) == len(m.points) - (SHAPE[0] + 1) * (SHAPE[1] + 1)
    assert np.all(guard.ratios(np.ones_like(m.points) * 0.012) == 1)
    u = np.zeros_like(m.points)
    lo, hi = m.indices[4, 3, [1, -2]]
    d = m.points[hi] - m.points[lo]
    # Take up 80% of the void space. No element is inverted.
    u[hi] = -0.8 * d
    assert guard(u) == pytest.approx(0.2)
    u[hi] = -1.1 * d
    with pytest.raises(ValueError, match="clearance lost"):
        guard(u)


def test_profile_guard_and_rigid_motion():
    from pathlib import Path

    from terra.cli import read_case

    c = read_case(Path(__file__).parents[1] / "cases" / "wing-sharp.json")
    c.pop("kind")
    m = hollow()
    s = ProfileSkin(m, WingCase(**dict(c, shape=list(SHAPE), alpha_deg=13, skin_panels=42)))
    guard = WingClearance(m, s)
    assert guard(np.zeros_like(m.points)) == pytest.approx(1)
    a = np.deg2rad(10)
    r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    u = m.points @ (r.T - np.eye(3)) + np.array([0.012, 0, -0.006])
    assert guard(u) == pytest.approx(np.cos(a))
    lo, hi = s.profile_pairs
    assert len(lo) == 41 * 8
    assert np.max(abs(s.reference[lo, 1] - s.reference[hi, 1])) < 1e-12
    # Check the independent fluid map by deliberately replacing one pair.
    s.profile_pairs = (np.array([lo[0]]), np.array([hi[0]]))
    guard = WingClearance(m, s)
    assert guard(u) == pytest.approx(np.cos(a))
