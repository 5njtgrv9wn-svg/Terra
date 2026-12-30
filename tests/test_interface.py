import numpy as np
import pytest

from terra.interface import Interface
from terra.mesh import block, boundary_faces, tube, wing


@pytest.mark.parametrize(
    "mesh",
    [
        block((2.0, 1.0, 0.4), (4, 2, 1)),
        tube(0.4, 0.5, 1.2, (2, 11, 2)),
        wing(1.3, 2.6, 12.0, (9, 6, 3)),
    ],
)
def test_conservation(mesh):
    s = mesh.surface(subdivision=(2, 3))
    np.testing.assert_allclose(np.sum(s.area[:, None] * s.normal, axis=0), 0.0, atol=4e-14)
    rng = np.random.default_rng(100)
    u = 1e-6 * rng.normal(size=mesh.points.shape)
    v = rng.normal(size=mesh.points.shape)
    f = rng.normal(size=(s.count, 3))
    for error in s.balance(u, v, f).values():
        np.testing.assert_allclose(error, 0.0, atol=2e-12)
    # Integrated pressure does exactly p times the first variation of volume.
    force = s.pressure(3.2)
    vol = np.sum(s.area * (s.normal * s.reference).sum(axis=1)) / 3.0
    assert np.sum(force * mesh.points) == pytest.approx(-3.2 * 3 * vol)
    assert len(boundary_faces(mesh.cells)) == len(s.faces)
    assert vol > 0


def test_pressure_and_shear_signs():
    mesh = block((2, 3, 1), (2, 1, 2))
    face = mesh.surface("z+")
    f = face.pressure([20, 10], shear=[[1, 0, 0], [0, 2, 0]])
    np.testing.assert_allclose(f.sum(axis=0), [3, 6, -90])
    mesh = tube(0.5, 0.6, 1.0, (2, 16, 3))
    for name, sign in [("bore", 1), ("outer", -1)]:
        surface = mesh.surface(name)
        load = surface.pressure(1.0)
        radial_work = (load[:, :2] * mesh.points[:, :2]).sum()
        assert sign * radial_work > 0


def test_invalid_quadrature_and_inversion():
    mesh = block((1, 1, 1), (1, 1, 1))
    faces = mesh.patches["z+"]
    with pytest.raises(ValueError):
        Interface(mesh.points, np.vstack([faces, faces[:, ::-1]]))
    for q in ([[0, 0, 0.5, 0.9]], [[1, 0.25, 0.75, 1]], [[0, 1.1, 0, 1]]):
        with pytest.raises(ValueError):
            Interface(mesh.points, faces, quadrature=q)
    x = Interface(mesh.points, faces, quadrature=[[0, 0.25, 0.75, 1]])
    np.testing.assert_allclose(x.reference, [[0.25, 0.75, 1.0]])
    with pytest.raises(ValueError, match="inverted"):
        x.wall(mesh.points * [-2.0, 0.0, 0.0], mesh.points * 0.0)
