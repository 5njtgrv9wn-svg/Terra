"""Independent occupancy counts including exchanges at constant body volume."""

import numpy as np
import pytest

from terra.mesh import block
from terra.sharp import Skin
from tools.beam_orbit import setup
from tools.neutral_mode import reference
from tools.orbit_sites import changes, metrics, predict, verify


@pytest.mark.parametrize("direction", [0, 1, 2])
def test_simultaneous_changes_in_a_translating_cube(direction):
    s = Skin(block((2, 2, 2), (1, 1, 1)))
    p = s.reference - [0.22, 0.31, 0.46]
    u = np.zeros((1, len(p), 3))
    u[:, :, direction] = 1
    weights = np.array([[0.0], [0.18], [0.55], [0.2], [0.0]])
    r = changes(p, s.triangles, u, weights, 0.55 * u[0])
    np.testing.assert_array_equal(r["solid_sites"], [8] * 4)
    for k in ("covered_sites", "uncovered_sites"):
        np.testing.assert_array_equal(r[k], [0, 4, 4, 0])
    assert len(r["sites"]) == 8
    assert metrics(r, 4)["steps_with_change"] == 2
    verify(r, r)
    with pytest.raises(ValueError, match="covered_sites"):
        verify(r, dict(r, covered_sites=np.zeros(4)))
    with pytest.raises(ValueError, match="reference"):
        changes(p, s.triangles, u, weights[1:], u[0])


def test_static_box_and_open_surface():
    s = Skin(block((2, 2, 2), (1, 1, 1)))
    p = s.reference - [0.22, 0.31, 0.46]
    w = np.zeros((3, 1))
    shapes = np.zeros((1, len(p), 3))
    r = changes(p, s.triangles, shapes, w, shapes[0])
    assert r["fixed"] == 8 and r["candidates"] == 0
    np.testing.assert_array_equal(r["solid_sites"], [8, 8])
    assert r["sites"].shape == (0, 3)
    top = (s.reference[s.triangles][:, :, 2] == 2).all(axis=1)
    with pytest.raises(ValueError, match="open vertical ray"):
        changes(p, s.triangles[~top], shapes, w, shapes[0])
    with pytest.raises(ValueError, match="motion bound"):
        changes(p, s.triangles, shapes, w, shapes[0] - 1)


def test_half_cell_placement_has_no_classification_changes():
    ref = reference()
    settings = setup(ref, "sharp", 16, 0.05, offset=0.5)
    d = predict(settings, ref)
    assert d["fixed"] == 960
    assert len(d["solid_sites"]) == settings["beam"]["steps"]
    assert np.all(d["solid_sites"] == 960)
    with pytest.raises(ValueError, match="prescribed orbit"):
        predict(dict(settings, steps_per_period=20), ref)
    with pytest.raises(ValueError, match="changed clock"):
        predict(dict(settings, periods_scored=3), ref)
    with pytest.raises(ValueError, match="sharp-wall"):
        predict(setup(ref, "roma", 16, 0.05), ref)
