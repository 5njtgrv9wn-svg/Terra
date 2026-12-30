"""The load-path projection is defined on the original mesh, even after cuts."""

import numpy as np
import pytest

from tools.envelope_audit import column_maps


def test_projection_preserves_volume_weighted_energy_and_critical_values():
    # Four through-thickness columns. The first retains its outer cells.
    shape = (2, 2, 3)
    ids = np.array([0, 2, 5, 6, 7, 8, 11])
    volume = np.array([2.0, 3, 1, 3, 1, 5, 1])
    vm = np.array([7.0, 9, 3, 4, 8, 2, 5])
    density = np.array([5.0, 7, 1, 8, 5, 7, 0])
    maps = column_maps(shape, ids, volume, vm, density)
    np.testing.assert_array_equal(maps["cell_count"], [[2, 1], [3, 1]])
    np.testing.assert_array_equal(maps["peak_stress_Pa"], [[9, 3], [8, 5]])
    np.testing.assert_allclose(maps["mean_elastic_J"], [[31, 1], [64, 0]])
    np.testing.assert_allclose(maps["energy_fraction"].sum(), 1)
    np.testing.assert_allclose(maps["mean_elastic_J"].sum(), volume @ density)
    order = [3, 2, 6, 4, 5, 0, 1]
    shuffled = column_maps(shape, ids[order], volume[order], vm[order], density[order])
    for name, values in maps.items():
        np.testing.assert_array_equal(shuffled[name], values)
    with pytest.raises(ValueError, match="repeated"):
        column_maps(shape, ids * 0, volume, vm, density)
    with pytest.raises(ValueError, match="loaded"):
        column_maps(shape, ids, volume, vm, density * 0)
