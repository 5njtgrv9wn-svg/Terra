"""A compact mesh must retain each cell's physical law and material frame."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest

from terra.materials import Material, get_material
from terra.mesh import block
from terra.solid import Solid
from terra.solid_archive import archive_solid, material_arrays


def _model(laws):
    mesh = block((0.2, 0.01, 0.02), (len(laws), 1, 1))
    axes = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    return Solid(mesh.points, mesh.cells, laws, mesh.nodes("x-"), orientations=axes)


def test_distinct_default_ids_round_trip_with_named_and_catalog_materials():
    a = Material.isotropic(53e9, 0.3, 2500)
    b = Material.transverse(175e9, 7e9, 0.25, 0.4, 3.5e9, 1600)
    c = Material.isotropic(53e9, 0.3, 2600)
    named = Material.isotropic(100e9, 0.25, 3100, id="custom-2")
    solid = _model([a, b, replace(a), c, named, b, get_material("copper")])
    arrays = material_arrays(solid)
    np.testing.assert_array_equal(
        arrays["material_ids"],
        ["custom", "custom-3", "custom", "custom-4", "custom-2", "custom-3", "copper"],
    )
    record = dict(points=solid.points, cells=solid.cells, fixed=solid.fixed, **arrays)
    direct = archive_solid(record)
    np.testing.assert_array_equal(direct.K.toarray(), solid.K.toarray())
    saved = BytesIO()
    np.savez(saved, **record)
    saved.seek(0)
    with np.load(saved, allow_pickle=False) as archive:
        replay = archive_solid(archive)
    assert [m.properties for m in replay.materials] == [m.properties for m in solid.materials]
    np.testing.assert_array_equal(solid.orientations, replay.orientations)
    np.testing.assert_array_equal(solid.K.toarray(), replay.K.toarray())
    np.testing.assert_array_equal(solid.M.toarray(), replay.M.toarray())
    np.testing.assert_array_equal(material_arrays(replay)["material_ids"], arrays["material_ids"])


def test_named_conflicts_cannot_silently_replace_materials():
    a = Material.isotropic(70e9, 0.3, 2700, id="coupon")
    with pytest.raises(ValueError, match="share ID"):
        material_arrays(_model([a, replace(a, E=75e9)]))
    with pytest.raises(ValueError, match="shadow"):
        material_arrays(_model([replace(a, id="copper")]))
    with pytest.raises(ValueError, match="catalog ID"):
        material_arrays(_model([replace(get_material("copper"), E=75e9)]))
